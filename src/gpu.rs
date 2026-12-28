//! The renderer: a small Vulkan device of the mod's own that draws [`Film`] poses off screen and
//! reads the finished picture back for the host to show.

use std::ffi::CStr;

use ash::vk;

use crate::film::{Draw, Film, Lens, POST, RATE, Source};
use crate::view::{Mat4, Stage};

const SAMPLES: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_8;
const STAGE_SAMPLES: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;
const TONE: vk::Format = vk::Format::R8_UNORM;
const HALF: vk::Format = vk::Format::R16_SFLOAT;
const RGBA: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DEPTH: vk::Format = vk::Format::D32_SFLOAT;

// The pictures of `develop.comp`.
const LEAD: usize = 0;
const MATTE: usize = 6;
const FAR: usize = 7;
const HALOS: usize = 8;
const SCRATCH: usize = 11;
const RESULT: usize = 12;
const GLOW: usize = 13;
const FAR_SOFT: usize = 14;
const PICTURES: usize = 15;

const POSED_BYTES: u64 = 24 << 20;
/// How thick the bars round the stage's opening are, for a width of 1.
pub const FRAME_BAR: f32 = 0.012;
const FRAME_BYTES: u64 = 512;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!("../shaders/", $name, ".spv"))
    };
}

type Res<T> = Result<T, String>;

pub(crate) fn vk_err(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("{what}: {e}")
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    map: *mut u8,
    size: u64,
}

#[derive(Clone, Copy, Default)]
struct Image {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

/// What depends on the size of the picture.
/// What one picture in the making has to itself. There are two, so that the next is started while the
/// card is still at the last: beside the game each of them waits for the card's turn.
struct Slot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    set: vk::DescriptorSet,
    posed: Buffer,
    frame: Buffer,
    read: Buffer,
    busy: bool,
}

struct Targets {
    size: [u32; 2],
    /// The film's pictures, or the stage's: the card's memory is the game's first.
    film: bool,
    gate: [u32; 2],
    tone_ms: Image,
    depth_ms: Image,
    pictures: [Image; PICTURES],
    out: Image,
    stage_ms: Image,
    stage_depth: Image,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    matrix: [f32; 12],
    lens: [f32; 4],
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FrameData {
    pub vp: Mat4,
    pub world: Mat4,
    pub eye: [f32; 4],
    pub zmap: [f32; 4],
    pub look: [f32; 4],
    pub was: Mat4,
    pub zwas: [f32; 4],
    pub post: [f32; POST],
}

pub(crate) fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: only `repr(C)` structs of `f32` and plain numbers without padding are passed here.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// The view of the film to draw.
pub enum Shown<'a> {
    Film,
    Stage(&'a Stage),
}

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    pool: vk::CommandPool,
    /// The one to use next, which the card is done with, and the other.
    now: Slot,
    then: Slot,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    set_pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    film_pipe: vk::Pipeline,
    stage_pipe: vk::Pipeline,
    gauss: vk::Pipeline,
    develop: vk::Pipeline,
    glow: vk::Pipeline,
    finish: vk::Pipeline,
    still: Buffer,
    index: Buffer,
    noise: Buffer,
    cube_vertex: u32,
    cube_index: u32,
    targets: Option<Targets>,
    pub name: String,
    draws: Vec<Draw>,
    bent: Vec<[f32; 3]>,
}

// SAFETY: the mapped pointers and handles are used by the one thread that owns the `Gpu`.
unsafe impl Send for Gpu {}

pub(crate) const CUBE: [[f32; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];
pub(crate) const CUBE_INDICES: [u32; 36] = [
    0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3,
];

/// The stage's back wall and the frame round its opening, front and back: unit cubes put in place,
/// which of the two each is, and its tone.
pub(crate) fn walls(depth: f32, background: f32) -> [([f32; 12], f32, f32); 5] {
    let boxed = |lo: [f32; 3], hi: [f32; 3]| {
        [hi[0] - lo[0], 0.0, 0.0, lo[0], 0.0, hi[1] - lo[1], 0.0, lo[1], 0.0, 0.0, hi[2] - lo[2], lo[2]]
    };
    let back = -depth * 1.13;
    let (e, z) = (FRAME_BAR, [back - 0.014, 0.0]);
    [
        (boxed([-0.5, -0.375, back - 0.012], [0.5, 0.375, back]), 1.0, background),
        (boxed([-0.5 - e, -0.375 - e, z[0]], [0.5 + e, -0.375, z[1] + 0.004]), 2.0, 0.0),
        (boxed([-0.5 - e, 0.375, z[1] - e], [0.5 + e, 0.375 + e, z[1] + 0.004]), 2.0, 0.0),
        (boxed([-0.5 - e, -0.375, z[1] - e], [-0.5, 0.375, z[1] + 0.004]), 2.0, 0.0),
        (boxed([0.5, -0.375, z[1] - e], [0.5 + e, 0.375, z[1] + 0.004]), 2.0, 0.0),
    ]
}

/// Blur radii of the sword halo, in 512ths of the gate's width.
const HALO_SIGMA: [f32; 3] = [3.62, 7.92, 16.6];

impl Gpu {
    pub fn new(film: &Film) -> Res<Self> {
        // SAFETY: plain Vulkan set-up; handles made here live until `Drop`.
        unsafe { Self::create(film) }
    }

    unsafe fn create(film: &Film) -> Res<Self> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("Vulkan loader: {e}"))?;
            let app = vk::ApplicationInfo::default().application_name(c"mod").api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
                .map_err(vk_err("vkCreateInstance"))?;
            let physical = instance
                .enumerate_physical_devices()
                .map_err(vk_err("vkEnumeratePhysicalDevices"))?
                .into_iter()
                .filter(|&p| instance.get_physical_device_properties(p).api_version >= vk::API_VERSION_1_3)
                .min_by_key(|&p| match instance.get_physical_device_properties(p).device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    _ => 2,
                })
                .ok_or("no Vulkan 1.3 device")?;
            let props = instance.get_physical_device_properties(physical);
            let name = props
                .device_name_as_c_str()
                .map(CStr::to_string_lossy)
                .map_or_else(|_| "?".into(), |n| n.into_owned());
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
                .ok_or("no graphics queue")? as u32;
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[0.5])];
            let have = instance.get_physical_device_features(physical);
            if have.shader_clip_distance == 0 || have.shader_storage_image_extended_formats == 0 {
                return Err("the card lacks clip distances or R16F storage images".into());
            }
            let features = vk::PhysicalDeviceFeatures::default()
                .shader_clip_distance(true)
                .shader_storage_image_extended_formats(true);
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
            let device = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queues)
                        .enabled_features(&features)
                        .push_next(&mut v13),
                    None,
                )
                .map_err(vk_err("vkCreateDevice"))?;
            let memory = instance.get_physical_device_memory_properties(physical);
            let queue = device.get_device_queue(family, 0);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(vk_err("vkCreateCommandPool"))?;
            let cmd = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2),
                )
                .map_err(vk_err("vkAllocateCommandBuffers"))?;
            let fence = || device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_err("vkCreateFence"));
            let fences = [fence()?, fence()?];
            let sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )
                .map_err(vk_err("vkCreateSampler"))?;

            let all = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
            let bind = |binding, kind, count| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(kind)
                    .descriptor_count(count)
                    .stage_flags(all)
            };
            let bindings = [
                bind(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, PICTURES as u32),
                bind(1, vk::DescriptorType::STORAGE_IMAGE, PICTURES as u32),
                bind(2, vk::DescriptorType::STORAGE_BUFFER, 1),
                bind(3, vk::DescriptorType::STORAGE_BUFFER, 1),
                bind(4, vk::DescriptorType::STORAGE_IMAGE, 1),
            ];
            let set_layout = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .map_err(vk_err("vkCreateDescriptorSetLayout"))?;
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 2 * PICTURES as u32,
                },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 2 * (PICTURES as u32 + 1) },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 4 },
            ];
            let set_pool = device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes), None)
                .map_err(vk_err("vkCreateDescriptorPool"))?;
            let layouts = [set_layout];
            let sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default().descriptor_pool(set_pool).set_layouts(&[set_layout; 2]),
                )
                .map_err(vk_err("vkAllocateDescriptorSets"))?;
            let ranges = [vk::PushConstantRange { stage_flags: all, offset: 0, size: size_of::<Push>() as u32 }];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges),
                    None,
                )
                .map_err(vk_err("vkCreatePipelineLayout"))?;

            let null = Buffer { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), map: std::ptr::null_mut(), size: 0 };
            let null = || Buffer { ..null };
            let slot = |i: usize| Slot {
                cmd: cmd[i],
                fence: fences[i],
                set: sets[i],
                posed: null(),
                frame: null(),
                read: null(),
                busy: false,
            };
            let mut gpu = Self {
                _entry: entry,
                instance,
                device,
                memory,
                queue,
                pool,
                now: slot(0),
                then: slot(1),
                sampler,
                set_layout,
                set_pool,
                layout,
                film_pipe: vk::Pipeline::null(),
                stage_pipe: vk::Pipeline::null(),
                gauss: vk::Pipeline::null(),
                develop: vk::Pipeline::null(),
                glow: vk::Pipeline::null(),
                finish: vk::Pipeline::null(),
                still: null(),
                index: null(),
                noise: null(),
                cube_vertex: (film.vertices().len() / 3) as u32,
                cube_index: film.indices().len() as u32,
                targets: None,
                name,
                draws: Vec::new(),
                bent: Vec::new(),
            };
            // From here `Drop` cleans up after an error.
            gpu.film_pipe = gpu.graphics(spv!("film.vert"), spv!("film.frag"), TONE, SAMPLES)?;
            gpu.stage_pipe = gpu.graphics(spv!("stage.vert"), spv!("stage.frag"), RGBA, STAGE_SAMPLES)?;
            gpu.gauss = gpu.compute(spv!("gauss.comp"))?;
            gpu.develop = gpu.compute(spv!("develop.comp"))?;
            gpu.glow = gpu.compute(spv!("glow.comp"))?;
            gpu.finish = gpu.compute(spv!("finish.comp"))?;

            let vertex = vk::BufferUsageFlags::VERTEX_BUFFER;
            gpu.still = gpu.upload(vertex, &[bytes(film.vertices()), bytes(&CUBE)])?;
            gpu.index = gpu.upload(vk::BufferUsageFlags::INDEX_BUFFER, &[bytes(film.indices()), bytes(&CUBE_INDICES)])?;
            let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
            gpu.noise = gpu.upload(storage, &[bytes(film.noise())])?;
            for _ in 0..2 {
                gpu.now.posed = gpu.buffer(POSED_BYTES, vertex, Self::HOST)?;
                gpu.now.frame = gpu.buffer(FRAME_BYTES, storage, Self::HOST)?;
                for (binding, buffer) in [(2, &gpu.now.frame), (3, &gpu.noise)] {
                    let info = [vk::DescriptorBufferInfo { buffer: buffer.buffer, offset: 0, range: vk::WHOLE_SIZE }];
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(gpu.now.set)
                        .dst_binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&info);
                    gpu.device.update_descriptor_sets(&[write], &[]);
                }
                gpu.swap();
            }
            Ok(gpu)
        }
    }

    const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw() | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    );

    unsafe fn allocate(&self, need: vk::MemoryRequirements, flags: vk::MemoryPropertyFlags) -> Res<vk::DeviceMemory> {
        let kinds = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let fits = |want: vk::MemoryPropertyFlags| {
            kinds.iter().enumerate().position(|(i, k)| need.memory_type_bits >> i & 1 != 0 && k.property_flags.contains(want))
        };
        let kind = fits(flags)
            .or_else(|| fits(flags & Self::HOST))
            .ok_or("no fitting memory type")? as u32;
        let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind);
        unsafe { self.device.allocate_memory(&info, None) }.map_err(vk_err("vkAllocateMemory"))
    }

    unsafe fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, flags: vk::MemoryPropertyFlags) -> Res<Buffer> {
        unsafe {
            let d = &self.device;
            let buffer = d
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)
                .map_err(vk_err("vkCreateBuffer"))?;
            let made = self.allocate(d.get_buffer_memory_requirements(buffer), flags).and_then(|memory| {
                d.bind_buffer_memory(buffer, memory, 0).map_err(vk_err("vkBindBufferMemory"))?;
                let map = if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                    d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(vk_err("vkMapMemory"))?.cast()
                } else {
                    std::ptr::null_mut()
                };
                Ok(Buffer { buffer, memory, map, size })
            });
            if made.is_err() {
                d.destroy_buffer(buffer, None);
            }
            made
        }
    }

    unsafe fn free(&self, b: &Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    unsafe fn upload(&self, usage: vk::BufferUsageFlags, parts: &[&[u8]]) -> Res<Buffer> {
        unsafe {
            let size = parts.iter().map(|p| p.len() as u64).sum();
            let from = self.buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, Self::HOST)?;
            let mut at = 0;
            for part in parts {
                std::ptr::copy_nonoverlapping(part.as_ptr(), from.map.add(at), part.len());
                at += part.len();
            }
            let to = self.buffer(size, usage | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let done = to.and_then(|to| {
                self.begin()?;
                self.device.cmd_copy_buffer(self.now.cmd, from.buffer, to.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
                self.submit()?;
                Ok(to)
            });
            self.free(&from);
            done
        }
    }

    unsafe fn image(&self, [w, h]: [u32; 2], format: vk::Format, samples: vk::SampleCountFlags, usage: vk::ImageUsageFlags) -> Res<Image> {
        unsafe {
            let d = &self.device;
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(samples)
                .usage(usage);
            let image = d.create_image(&info, None).map_err(vk_err("vkCreateImage"))?;
            let memory = match self.allocate(d.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_image(image, None);
                    return Err(e);
                }
            };
            let aspect = if format == DEPTH { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            let range = vk::ImageSubresourceRange { aspect_mask: aspect, level_count: 1, layer_count: 1, ..Default::default() };
            let mut made = Image { image, memory, view: vk::ImageView::null() };
            let view = d.bind_image_memory(image, memory, 0).and_then(|()| {
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range);
                d.create_image_view(&info, None)
            });
            match view {
                Ok(view) => made.view = view,
                Err(e) => {
                    self.drop_image(&made);
                    return Err(format!("image: {e}"));
                }
            }
            Ok(made)
        }
    }

    unsafe fn drop_image(&self, i: &Image) {
        unsafe {
            self.device.destroy_image_view(i.view, None);
            self.device.destroy_image(i.image, None);
            self.device.free_memory(i.memory, None);
        }
    }

    unsafe fn shader(&self, code: &[u8]) -> Res<vk::ShaderModule> {
        let words: Vec<u32> = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
            .map_err(vk_err("vkCreateShaderModule"))
    }

    unsafe fn compute(&self, code: &[u8]) -> Res<vk::Pipeline> {
        unsafe {
            let module = self.shader(code)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
            let made = self.device.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            self.device.destroy_shader_module(module, None);
            made.map(|p| p[0]).map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
        }
    }

    unsafe fn graphics(&self, vert: &[u8], frag: &[u8], format: vk::Format, samples: vk::SampleCountFlags) -> Res<vk::Pipeline> {
        unsafe {
            let (v, f) = (self.shader(vert)?, self.shader(frag)?);
            let stage = |s, m| vk::PipelineShaderStageCreateInfo::default().stage(s).module(m).name(c"main");
            let stages = [stage(vk::ShaderStageFlags::VERTEX, v), stage(vk::ShaderStageFlags::FRAGMENT, f)];
            let bindings = [vk::VertexInputBindingDescription { binding: 0, stride: 12, input_rate: vk::VertexInputRate::VERTEX }];
            let attributes = [vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 }];
            let input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attributes);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::GREATER);
            let attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
            let formats = [format];
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&formats)
                .depth_attachment_format(DEPTH);
            let info = [vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.layout)
                .push_next(&mut rendering)];
            let made = self.device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None);
            self.device.destroy_shader_module(v, None);
            self.device.destroy_shader_module(f, None);
            made.map(|p| p[0]).map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))
        }
    }

    unsafe fn begin(&self) -> Res<()> {
        let info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { self.device.begin_command_buffer(self.now.cmd, &info) }.map_err(vk_err("vkBeginCommandBuffer"))
    }

    fn swap(&mut self) {
        std::mem::swap(&mut self.now, &mut self.then);
    }

    unsafe fn send(&self) -> Res<()> {
        unsafe {
            let d = &self.device;
            d.end_command_buffer(self.now.cmd).map_err(vk_err("vkEndCommandBuffer"))?;
            let cmds = [self.now.cmd];
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.now.fence)
                .map_err(vk_err("vkQueueSubmit"))
        }
    }

    unsafe fn wait(&self) -> Res<()> {
        unsafe {
            let fence = [self.now.fence];
            self.device.wait_for_fences(&fence, true, 5_000_000_000).map_err(vk_err("vkWaitForFences"))?;
            self.device.reset_fences(&fence).map_err(vk_err("vkResetFences"))
        }
    }

    unsafe fn submit(&self) -> Res<()> {
        unsafe {
            self.send()?;
            self.wait()
        }
    }

    /// Waits for the picture still in the making, if there is one, and forgets it.
    pub fn settle(&mut self) -> Res<()> {
        if !std::mem::take(&mut self.then.busy) {
            return Ok(());
        }
        self.swap();
        // SAFETY: its commands were sent, and nothing has waited for them yet.
        let done = unsafe { self.wait() };
        self.swap();
        done
    }

    unsafe fn resize(&mut self, size: [u32; 2], film: bool) -> Res<()> {
        unsafe {
            if self.targets.as_ref().is_some_and(|t| t.size == size && t.film == film) {
                return Ok(());
            }
            self.settle()?;
            self.drop_targets();
            // The film's 4:3 gate, as large as fits.
            let gate = if size[0] * 3 >= size[1] * 4 { [size[1] * 4 / 3 & !1, size[1]] } else { [size[0], size[0] * 3 / 4 & !1] };
            use vk::ImageUsageFlags as U;
            let one = vk::SampleCountFlags::TYPE_1;
            let mut t = Targets {
                size,
                film,
                gate,
                tone_ms: Image::default(),
                depth_ms: Image::default(),
                pictures: [Image::default(); PICTURES],
                out: Image::default(),
                stage_ms: Image::default(),
                stage_depth: Image::default(),
            };
            let fill = |t: &mut Targets| -> Res<()> {
                if film {
                    t.tone_ms = self.image(gate, TONE, SAMPLES, U::COLOR_ATTACHMENT | U::TRANSFER_SRC)?;
                    t.depth_ms = self.image(gate, DEPTH, SAMPLES, U::DEPTH_STENCIL_ATTACHMENT)?;
                    for (i, p) in t.pictures.iter_mut().enumerate() {
                        *p = if i < HALOS {
                            self.image(gate, TONE, one, U::TRANSFER_DST | U::SAMPLED)?
                    } else {
                        self.image(gate, HALF, one, U::STORAGE | U::SAMPLED)?
                    };
                }
                } else {
                    t.stage_ms = self.image(size, RGBA, STAGE_SAMPLES, U::COLOR_ATTACHMENT | U::TRANSFER_SRC)?;
                    t.stage_depth = self.image(size, DEPTH, STAGE_SAMPLES, U::DEPTH_STENCIL_ATTACHMENT)?;
                }
                t.out = self.image(size, RGBA, one, U::STORAGE | U::TRANSFER_SRC | U::TRANSFER_DST)?;
                Ok(())
            };
            let filled = fill(&mut t);
            self.targets = Some(t);
            if let Err(e) = filled {
                self.drop_targets();
                return Err(e);
            }
            let len = u64::from(size[0]) * u64::from(size[1]) * 4;
            let cached = Self::HOST | vk::MemoryPropertyFlags::HOST_CACHED;
            for _ in 0..2 {
                self.now.read = self.buffer(len, vk::BufferUsageFlags::TRANSFER_DST, cached)?;
                self.swap();
            }
            let t = self.targets.as_ref().unwrap();
            let general = vk::ImageLayout::GENERAL;
            for set in [self.now.set, self.then.set] {
                for (i, p) in t.pictures.iter().enumerate().filter(|_| film) {
                    let info = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: p.view, image_layout: general }];
                    let write = |binding, kind| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .dst_array_element(i as u32)
                            .descriptor_type(kind)
                            .image_info(&info)
                    };
                    self.device.update_descriptor_sets(&[write(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER)], &[]);
                    // The shaders write only the later pictures; the first ones stand in with a valid view.
                    let store = [vk::DescriptorImageInfo { image_view: t.pictures[i.max(HALOS)].view, ..info[0] }];
                    let write = vk::WriteDescriptorSet { p_image_info: store.as_ptr(), ..write(1, vk::DescriptorType::STORAGE_IMAGE) };
                    self.device.update_descriptor_sets(&[write], &[]);
                }
                let info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: t.out.view, image_layout: general }];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&info);
                self.device.update_descriptor_sets(&[write], &[]);
            }
            // Everything stays in GENERAL from here on.
            self.begin()?;
            let color = [t.tone_ms, t.out, t.stage_ms];
            let images = t.pictures.iter().chain(&color).map(|i| (i, vk::ImageAspectFlags::COLOR));
            let depths = [t.depth_ms, t.stage_depth];
            let barriers: Vec<_> = images
                .chain(depths.iter().map(|i| (i, vk::ImageAspectFlags::DEPTH)))
                .filter(|(i, _)| i.image != vk::Image::null())
                .map(|(i, aspect_mask)| {
                    vk::ImageMemoryBarrier::default()
                        .image(i.image)
                        .new_layout(general)
                        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask, level_count: 1, layer_count: 1, ..Default::default() })
                })
                .collect();
            let every = vk::PipelineStageFlags::ALL_COMMANDS;
            self.device.cmd_pipeline_barrier(self.now.cmd, every, every, vk::DependencyFlags::empty(), &[], &[], &barriers);
            self.submit()
        }
    }

    unsafe fn drop_targets(&mut self) {
        for _ in 0..2 {
            let none = Buffer { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), map: std::ptr::null_mut(), size: 0 };
            let read = std::mem::replace(&mut self.now.read, none);
            unsafe { self.free(&read) };
            self.swap();
        }
        if let Some(t) = self.targets.take() {
            unsafe {
                for i in t.pictures.iter().chain(&[t.tone_ms, t.depth_ms, t.out, t.stage_ms, t.stage_depth]) {
                    self.drop_image(i);
                }
            }
        }
    }

    unsafe fn barrier(&self) {
        let memory = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        let every = vk::PipelineStageFlags::ALL_COMMANDS;
        unsafe { self.device.cmd_pipeline_barrier(self.now.cmd, every, every, vk::DependencyFlags::empty(), &memory, &[], &[]) };
    }

    unsafe fn push(&self, push: &Push) {
        let all = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
        unsafe { self.device.cmd_push_constants(self.now.cmd, self.layout, all, 0, bytes(std::slice::from_ref(push))) };
    }

    unsafe fn start_pass(&self, size: [u32; 2], color: Image, depth: Image, clear: [f32; 4], pipe: vk::Pipeline) {
        unsafe {
            let d = &self.device;
            let general = vk::ImageLayout::GENERAL;
            let colors = [vk::RenderingAttachmentInfo::default()
                .image_view(color.view)
                .image_layout(general)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: clear } })];
            let depth = vk::RenderingAttachmentInfo::default()
                .image_view(depth.view)
                .image_layout(general)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE);
            let extent = vk::Extent2D { width: size[0], height: size[1] };
            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent };
            let info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors).depth_attachment(&depth);
            d.cmd_begin_rendering(self.now.cmd, &info);
            d.cmd_bind_pipeline(self.now.cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            let viewport = vk::Viewport { x: 0.0, y: 0.0, width: size[0] as f32, height: size[1] as f32, min_depth: 0.0, max_depth: 1.0 };
            d.cmd_set_viewport(self.now.cmd, 0, &[viewport]);
            d.cmd_set_scissor(self.now.cmd, 0, &[area]);
            d.cmd_bind_index_buffer(self.now.cmd, self.index.buffer, 0, vk::IndexType::UINT32);
        }
    }

    /// Ends the pass and smooths its picture into `into`. Asking the pass itself to do that leaves
    /// blocks of stray colour along the edges with the driver the game runs on.
    unsafe fn end_pass(&self, [width, height]: [u32; 2], color: Image, into: Image) {
        let layer = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, layer_count: 1, ..Default::default() };
        let extent = vk::Extent3D { width, height, depth: 1 };
        let region = [vk::ImageResolve { src_subresource: layer, dst_subresource: layer, extent, ..Default::default() }];
        let general = vk::ImageLayout::GENERAL;
        unsafe {
            self.device.cmd_end_rendering(self.now.cmd);
            self.barrier();
            self.device.cmd_resolve_image(self.now.cmd, color.image, general, into.image, general, &region);
        }
    }

    unsafe fn draw(&self, draws: &[Draw], lens: &Lens, misc: impl Fn(&Draw) -> [f32; 4]) {
        unsafe {
            let d = &self.device;
            let mut bound = None;
            for draw in draws {
                let (posed, first) = match draw.source {
                    Source::Still(v) => (false, v),
                    Source::Posed(v) => (true, v),
                };
                if bound != Some(posed) {
                    bound = Some(posed);
                    let buffer = if posed { self.now.posed.buffer } else { self.still.buffer };
                    d.cmd_bind_vertex_buffers(self.now.cmd, 0, &[buffer], &[0]);
                }
                self.push(&Push { matrix: draw.matrix, lens: [lens.scale[0], lens.scale[1], lens.near, lens.far], misc: misc(draw) });
                d.cmd_draw_indexed(self.now.cmd, draw.indices, 1, draw.first_index, first as i32, 0);
            }
        }
    }

    unsafe fn dispatch(&self, pipe: vk::Pipeline, [w, h]: [u32; 2], a: [i32; 4], b: f32) {
        unsafe {
            self.barrier();
            let mut push = Push { matrix: [0.0; 12], lens: [0.0; 4], misc: [0.0; 4] };
            for (to, from) in push.matrix.iter_mut().zip(a) {
                *to = f32::from_bits(from as u32);
            }
            push.matrix[4] = b;
            self.device.cmd_bind_pipeline(self.now.cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            self.push(&push);
            self.device.cmd_dispatch(self.now.cmd, w.div_ceil(8), h.div_ceil(8), 1);
        }
    }

    unsafe fn blur(&self, gate: [u32; 2], from: usize, to: usize, sigma: f32) {
        unsafe {
            self.dispatch(self.gauss, gate, [from as i32, SCRATCH as i32, 0, 0], sigma);
            self.dispatch(self.gauss, gate, [SCRATCH as i32, to as i32, 1, 0], sigma);
        }
    }

    /// One picture, waited for: RGBA rows from the top.
    pub fn render(&mut self, film: &Film, seconds: f64, size: [u32; 2], shown: Shown<'_>) -> Res<&[u8]> {
        self.settle()?;
        // SAFETY: the slot in use is one the card is done with.
        unsafe { self.record(film, seconds, size, shown).and_then(|()| self.wait()) }?;
        Ok(self.pixels())
    }

    /// Starts a picture, and gives the one started by the call before, if that was as large.
    pub fn next(&mut self, film: &Film, seconds: f64, size: [u32; 2], shown: Shown<'_>) -> Res<Option<&[u8]>> {
        // SAFETY: as above; the slot sent is not touched again before it has been waited for.
        unsafe {
            self.record(film, seconds, size, shown)?;
            self.now.busy = true;
            self.swap();
            if !std::mem::take(&mut self.now.busy) {
                return Ok(None);
            }
            self.wait()?;
        }
        Ok(Some(self.pixels()))
    }

    fn pixels(&self) -> &[u8] {
        let read = &self.now.read;
        // SAFETY: `read` is mapped, `size` bytes long, and the card is done writing it.
        unsafe { std::slice::from_raw_parts(read.map, read.size as usize) }
    }

    unsafe fn record(&mut self, film: &Film, seconds: f64, size: [u32; 2], shown: Shown<'_>) -> Res<()> {
        unsafe {
            self.resize(size, matches!(shown, Shown::Film))?;
            // v8 is drawn on a 60 Hz clock, some moves on purpose in steps: show those very frames.
            let frame = (1 + (seconds * RATE + 1e-4) as i32).clamp(1, film.frames());
            let shot = film.shot(frame);
            let post = *film.post(shot, frame);
            let (mut draws, mut bent) = (std::mem::take(&mut self.draws), std::mem::take(&mut self.bent));
            draws.clear();
            bent.clear();
            let mut passes = Vec::with_capacity(8);
            let mut pose = |at: f32| {
                let first = draws.len();
                film.pose(shot, at, &mut draws, &mut bent);
                (first..draws.len(), film.lens(shot, at))
            };
            let lead = pose(frame as f32);
            passes.push((LEAD, lead.clone(), 0));
            let mut echoes = 0;
            if matches!(shown, Shown::Film) {
                echoes = post[6] as usize;
                for i in 0..echoes {
                    passes.push((LEAD + 1 + i, pose(frame as f32 - post[7 + 2 * i]), 0));
                }
                if post[17] != 0.0 {
                    passes.push((MATTE, lead.clone(), 1));
                }
                if post[18] > 0.0 {
                    passes.push((FAR, lead.clone(), 2));
                }
            }
            debug_assert!(echoes <= 5);
            let result = if size_of_val(&bent[..]) as u64 > POSED_BYTES {
                Err(format!("frame {frame}: {} bent vertices are too many", bent.len()))
            } else {
                std::ptr::copy_nonoverlapping(bent.as_ptr().cast::<u8>(), self.now.posed.map, size_of_val(&bent[..]));
                self.commands(&draws, &passes, &post, &lead.1, shown)
            };
            (self.draws, self.bent) = (draws, bent);
            result
        }
    }

    unsafe fn commands(
        &self,
        draws: &[Draw],
        passes: &[(usize, (std::ops::Range<usize>, Lens), u32)],
        post: &[f32; POST],
        lens: &Lens,
        shown: Shown<'_>,
    ) -> Res<()> {
        unsafe {
            let d = &self.device;
            let t = self.targets.as_ref().unwrap();
            let mut data = FrameData {
                vp: [[0.0; 4]; 4],
                world: [[0.0; 4]; 4],
                eye: [0.0; 4],
                zmap: [0.0; 4],
                look: [0.0, 1.0, 1.0, 0.0],
                was: [[0.0; 4]; 4],
                zwas: [0.0; 4],
                post: *post,
            };
            if let Shown::Stage(stage) = &shown {
                data.vp = stage.vp;
                data.world = stage.world;
                data.eye = [stage.eye[0], stage.eye[1], stage.eye[2], 1.0];
                data.zmap = stage.depth_map(lens, post[34], post[35]);
                data.look = [stage.depth, stage.alpha, 1.0, 0.0];
            }
            const { assert!(size_of::<FrameData>() as u64 <= FRAME_BYTES) };
            self.now.frame.map.cast::<FrameData>().write_unaligned(data);

            self.begin()?;
            for point in [vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::COMPUTE] {
                d.cmd_bind_descriptor_sets(self.now.cmd, point, self.layout, 0, &[self.now.set], &[]);
            }
            match shown {
                Shown::Film => {
                    let bg = post[1].clamp(0.0, 1.0);
                    for (into, (range, lens), kind) in passes {
                        self.barrier();
                        self.start_pass(t.gate, t.tone_ms, t.depth_ms, [bg, 0.0, 0.0, 1.0], self.film_pipe);
                        self.draw(&draws[range.clone()], lens, |draw| match kind {
                            0 => [draw.tone, 0.0, 0.0, 0.0],
                            1 => [f32::from(draw.arc), 0.0, 0.0, 0.0],
                            // `middle_fx.layer`: what lies beyond the dancer is out of focus.
                            _ => [draw.tone, 5.46, 0.0, 0.0],
                        });
                        self.end_pass(t.gate, t.tone_ms, t.pictures[*into]);
                    }
                    let unit = t.gate[0] as f32 / 512.0;
                    if post[18] > 0.0 {
                        self.blur(t.gate, FAR, FAR_SOFT, post[18] * unit);
                    }
                    if post[17] != 0.0 {
                        for (i, sigma) in HALO_SIGMA.iter().enumerate() {
                            self.blur(t.gate, MATTE, HALOS + i, sigma * unit);
                        }
                    }
                    self.dispatch(self.develop, t.gate, [0; 4], 0.0);
                    if post[2] > 0.0 {
                        self.blur(t.gate, RESULT, GLOW, 6.0 * unit);
                        self.dispatch(self.glow, t.gate, [0; 4], 0.0);
                    }
                    if post[3] > 0.0 {
                        self.blur(t.gate, RESULT, RESULT, post[3] * unit);
                    }
                    self.dispatch(self.finish, t.size, [0; 4], 0.0);
                }
                Shown::Stage(stage) => {
                    self.barrier();
                    self.start_pass(t.size, t.stage_ms, t.stage_depth, stage.sky, self.stage_pipe);
                    let (range, lens) = &passes[0].1;
                    self.draw(&draws[range.clone()], lens, |draw| [draw.tone, 0.0, 0.0, 0.0]);
                    let flat = Lens { scale: [1.0; 2], near: 0.0, far: 0.0 };
                    let cube = |matrix, wall, tone| {
                        let draw = Draw {
                            first_index: self.cube_index,
                            indices: CUBE_INDICES.len() as u32,
                            source: Source::Still(self.cube_vertex),
                            matrix,
                            tone,
                            arc: false,
                        };
                        self.draw(&[draw], &flat, |_| [tone, 0.0, wall, 0.0]);
                    };
                    for (matrix, wall, tone) in walls(stage.depth, post[1]) {
                        cube(matrix, wall, tone);
                    }
                    self.end_pass(t.size, t.stage_ms, t.out);
                }
            }
            self.barrier();
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, layer_count: 1, ..Default::default() })
                .image_extent(vk::Extent3D { width: t.size[0], height: t.size[1], depth: 1 });
            d.cmd_copy_image_to_buffer(self.now.cmd, t.out.image, vk::ImageLayout::GENERAL, self.now.read.buffer, &[region]);
            self.barrier();
            self.send()
        }
    }
}

/// The kinds of memory of a card another part of this program uses.
///
/// # Safety
/// `card` is a live handle from the same Vulkan loader, which finds the card's own driver by it.
pub unsafe fn memory_of(card: vk::PhysicalDevice) -> Res<vk::PhysicalDeviceMemoryProperties> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().application_name(c"mod").api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .map_err(vk_err("vkCreateInstance"))?;
        let memory = instance.get_physical_device_memory_properties(card);
        instance.destroy_instance(None);
        Ok(memory)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: nothing else uses the device; null handles are allowed.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.drop_targets();
            for b in [&self.still, &self.index, &self.noise] {
                self.free(b);
            }
            for slot in [&self.now, &self.then] {
                self.free(&slot.posed);
                self.free(&slot.frame);
                self.device.destroy_fence(slot.fence, None);
            }
            let d = &self.device;
            for p in [self.film_pipe, self.stage_pipe, self.gauss, self.develop, self.glow, self.finish] {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.set_pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_sampler(self.sampler, None);
            d.destroy_command_pool(self.pool, None);
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
