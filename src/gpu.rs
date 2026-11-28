// ============================================================================
// gpu.rs — Vulkan Render Pipeline, 256-LUT Curve, Compute Histogram,
// GPU Auto-Enhance Stats & Cropped Full-Resolution Offscreen Export
// ============================================================================

use std::borrow::Cow;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use image::RgbaImage;

use crate::presets::build_curve_lut;
use crate::shaders::{histogram_compute_wgsl, render_wgsl};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GradeParams {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub temperature: f32,
    pub tint: f32,
    pub vibrance: f32,
    pub saturation: f32,
    pub sharpen: f32,
    pub bloom: f32,
    pub vignette: f32,
    pub grain: f32,
    pub straighten_rad: f32,
    pub preset_id: f32,
    pub aces_enabled: f32,
    pub split_enabled: f32,
    pub split_x: f32,
    pub show_original: f32,
    pub show_grid: f32,
    pub zoom: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub viewport_w: f32,
    pub viewport_h: f32,
    pub image_w: f32,
    pub image_h: f32,
    pub export_mode: f32,
    pub nearest_mode: f32,
    pub out_linear: f32,
    pub rot90: f32,
    pub flip_h: f32,
    pub flip_v: f32,
    pub split_shadow_hue: f32,
    pub split_shadow_amt: f32,
    pub split_high_hue: f32,
    pub split_high_amt: f32,
    pub crop_x0: f32,
    pub crop_y0: f32,
    pub crop_x1: f32,
    pub crop_y1: f32,
    pub crop_preview: f32,
    pub _pad0: f32,
}

impl Default for GradeParams {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            temperature: 0.0,
            tint: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            sharpen: 0.0,
            bloom: 0.0,
            vignette: 0.0,
            grain: 0.0,
            straighten_rad: 0.0,
            preset_id: 0.0,
            aces_enabled: 0.0,
            split_enabled: 0.0,
            split_x: 0.5,
            show_original: 0.0,
            show_grid: 0.0,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            viewport_w: 1280.0,
            viewport_h: 720.0,
            image_w: 1280.0,
            image_h: 720.0,
            export_mode: 0.0,
            nearest_mode: 0.0,
            out_linear: 0.0,
            rot90: 0.0,
            flip_h: 0.0,
            flip_v: 0.0,
            split_shadow_hue: 0.58,
            split_shadow_amt: 0.0,
            split_high_hue: 0.10,
            split_high_amt: 0.0,
            crop_x0: 0.0,
            crop_y0: 0.0,
            crop_x1: 1.0,
            crop_y1: 1.0,
            crop_preview: 0.0,
            _pad0: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CurveLut {
    pub data: [[f32; 4]; 64],
}

impl Default for CurveLut {
    fn default() -> Self {
        build_curve_lut(&[0.0, 0.25, 0.5, 0.75, 1.0])
    }
}

#[derive(Clone)]
pub struct HistogramData {
    pub r: [f32; 256],
    pub g: [f32; 256],
    pub b: [f32; 256],
    pub luma: [f32; 256],
    pub raw_luma: [u32; 256],
}

impl Default for HistogramData {
    fn default() -> Self {
        Self {
            r: [0.0; 256],
            g: [0.0; 256],
            b: [0.0; 256],
            luma: [0.0; 256],
            raw_luma: [0; 256],
        }
    }
}

pub struct VulkanPhotoGpu {
    pub render_pipeline: wgpu::RenderPipeline,
    pub export_pipeline: wgpu::RenderPipeline,
    pub compute_pipeline: wgpu::ComputePipeline,
    pub render_bgl: wgpu::BindGroupLayout,
    pub compute_bgl: wgpu::BindGroupLayout,
    pub sampler_linear: wgpu::Sampler,
    pub sampler_nearest: wgpu::Sampler,
    pub uniform_buf: wgpu::Buffer,
    pub curve_buf: wgpu::Buffer,
    pub hist_storage: wgpu::Buffer,
    pub hist_readback: wgpu::Buffer,
    pub photo_tex: wgpu::Texture,
    pub render_bg: wgpu::BindGroup,
    pub compute_bg: wgpu::BindGroup,
    pub img_w: u32,
    pub img_h: u32,
    pub target_is_srgb: bool,
    pub histogram: HistogramData,
    pub base_raw_luma: [u32; 256],
}

impl VulkanPhotoGpu {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        initial_img: &RgbaImage,
    ) -> Self {
        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vulkanphoto_render_wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(render_wgsl())),
        });

        let hist_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vulkanphoto_histogram_wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(histogram_compute_wgsl())),
        });

        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render_layout"),
            bind_group_layouts: &[&render_bgl],
            push_constant_ranges: &[],
        });

        let make_pipeline = |fmt: wgpu::TextureFormat, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&render_layout),
                vertex: wgpu::VertexState {
                    module: &render_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: fmt,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let render_pipeline = make_pipeline(target_format, "vulkanphoto_screen_pipeline");
        let export_pipeline = make_pipeline(
            wgpu::TextureFormat::Rgba8Unorm,
            "vulkanphoto_export_pipeline",
        );

        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compute_layout"),
            bind_group_layouts: &[&compute_bgl],
            push_constant_ranges: &[],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vulkanphoto_hist_compute"),
            layout: Some(&compute_layout),
            module: &hist_shader,
            entry_point: Some("cs_histogram"),
            compilation_options: Default::default(),
            cache: None,
        });

        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade_uniforms"),
            size: std::mem::size_of::<GradeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let curve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("curve_lut_uniform"),
            size: std::mem::size_of::<CurveLut>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let identity_lut = CurveLut::default();
        queue.write_buffer(&curve_buf, 0, bytemuck::bytes_of(&identity_lut));

        let hist_bytes = (1024 * std::mem::size_of::<u32>()) as u64;
        let hist_storage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hist_storage"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hist_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hist_readback"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (photo_tex, render_bg, compute_bg) = Self::create_photo_resources(
            device,
            queue,
            initial_img,
            &render_bgl,
            &compute_bgl,
            &sampler_linear,
            &sampler_nearest,
            &uniform_buf,
            &curve_buf,
            &hist_storage,
        );

        let mut this = Self {
            render_pipeline,
            export_pipeline,
            compute_pipeline,
            render_bgl,
            compute_bgl,
            sampler_linear,
            sampler_nearest,
            uniform_buf,
            curve_buf,
            hist_storage,
            hist_readback,
            photo_tex,
            render_bg,
            compute_bg,
            img_w: initial_img.width(),
            img_h: initial_img.height(),
            target_is_srgb: target_format.is_srgb(),
            histogram: HistogramData::default(),
            base_raw_luma: [0; 256],
        };
        let mut base_p = GradeParams::default();
        base_p.image_w = this.img_w as f32;
        base_p.image_h = this.img_h as f32;
        this.update_histogram(device, queue, base_p, &identity_lut);
        this.base_raw_luma = this.histogram.raw_luma;
        this
    }

    #[allow(clippy::too_many_arguments)]
    fn create_photo_resources(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        img: &RgbaImage,
        render_bgl: &wgpu::BindGroupLayout,
        compute_bgl: &wgpu::BindGroupLayout,
        sampler_linear: &wgpu::Sampler,
        sampler_nearest: &wgpu::Sampler,
        uniform_buf: &wgpu::Buffer,
        curve_buf: &wgpu::Buffer,
        hist_storage: &wgpu::Buffer,
    ) -> (wgpu::Texture, wgpu::BindGroup, wgpu::BindGroup) {
        let size = wgpu::Extent3d {
            width: img.width().max(1),
            height: img.height().max(1),
            depth_or_array_layers: 1,
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("photo_source_tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            img.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * img.width()),
                rows_per_image: Some(img.height()),
            },
            size,
        );

        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_bg"),
            layout: render_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler_nearest),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: curve_buf.as_entire_binding(),
                },
            ],
        });

        let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compute_bg"),
            layout: compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hist_storage.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: curve_buf.as_entire_binding(),
                },
            ],
        });

        (tex, render_bg, compute_bg)
    }

    pub fn upload_image(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, img: &RgbaImage) {
        let (tex, rbg, cbg) = Self::create_photo_resources(
            device,
            queue,
            img,
            &self.render_bgl,
            &self.compute_bgl,
            &self.sampler_linear,
            &self.sampler_nearest,
            &self.uniform_buf,
            &self.curve_buf,
            &self.hist_storage,
        );
        self.photo_tex = tex;
        self.render_bg = rbg;
        self.compute_bg = cbg;
        self.img_w = img.width();
        self.img_h = img.height();

        // Capture raw ungraded GPU histogram once for instant Auto-Enhance!
        let mut base_p = GradeParams::default();
        base_p.image_w = self.img_w as f32;
        base_p.image_h = self.img_h as f32;
        let id_lut = CurveLut::default();
        self.update_histogram(device, queue, base_p, &id_lut);
        self.base_raw_luma = self.histogram.raw_luma;
    }

    pub fn update_histogram(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: GradeParams,
        curve_lut: &CurveLut,
    ) {
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.curve_buf, 0, bytemuck::bytes_of(curve_lut));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hist_compute_encoder"),
        });
        encoder.clear_buffer(&self.hist_storage, 0, None);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hist_compute_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, &self.compute_bg, &[]);
            cpass.dispatch_workgroups(512 / 16, 512 / 16, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.hist_storage,
            0,
            &self.hist_readback,
            0,
            (1024 * std::mem::size_of::<u32>()) as u64,
        );
        queue.submit(Some(encoder.finish()));

        let slice = self.hist_readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);

        if rx.recv().ok().and_then(|r| r.ok()).is_some() {
            let mapped = slice.get_mapped_range();
            let raw: &[u32] = bytemuck::cast_slice(&mapped);
            let max_bin = raw[1..255]
                .iter()
                .chain(raw[257..511].iter())
                .chain(raw[513..767].iter())
                .chain(raw[769..1023].iter())
                .copied()
                .max()
                .unwrap_or(1)
                .max(1) as f32;

            for i in 0..256 {
                self.histogram.r[i] = (raw[i] as f32 / max_bin).clamp(0.0, 1.0);
                self.histogram.g[i] = (raw[256 + i] as f32 / max_bin).clamp(0.0, 1.0);
                self.histogram.b[i] = (raw[512 + i] as f32 / max_bin).clamp(0.0, 1.0);
                self.histogram.luma[i] = (raw[768 + i] as f32 / max_bin).clamp(0.0, 1.0);
                self.histogram.raw_luma[i] = raw[768 + i];
            }
        }
        self.hist_readback.unmap();
    }

    /// Computes automatic studio Exposure, Contrast, Blacks, Whites & Shadows from GPU Luma Histogram!
    pub fn compute_auto_enhance(&self, p: &mut GradeParams) {
        let bins = &self.base_raw_luma;
        let total: u64 = bins.iter().map(|&v| v as u64).sum();
        if total == 0 {
            return;
        }
        let target_lo = (total as f64 * 0.015) as u64;
        let target_hi = (total as f64 * 0.985) as u64;

        let mut acc = 0u64;
        let mut p_lo = 0.0_f32;
        let mut p_hi = 1.0_f32;
        let mut found_lo = false;
        let mut sum_luma = 0.0_f64;

        for (i, &c) in bins.iter().enumerate() {
            acc += c as u64;
            sum_luma += (i as f64 / 255.0) * (c as f64);
            if !found_lo && acc >= target_lo {
                p_lo = i as f32 / 255.0;
                found_lo = true;
            }
            if acc >= target_hi {
                p_hi = i as f32 / 255.0;
                break;
            }
        }
        let mean = (sum_luma / total as f64) as f32;
        let span = (p_hi - p_lo).max(0.15);

        // Gently lift/pull exposure toward balanced mid-tone (0.48)
        p.exposure = ((0.48 - mean) * 1.45).clamp(-1.0, 1.2);
        // Stretch dynamic range cleanly if image looks flat/washed-out
        p.contrast = ((0.88 - span) * 0.70).clamp(-0.15, 0.45);
        p.blacks = (-p_lo * 0.75).clamp(-0.55, 0.15);
        p.whites = ((1.0 - p_hi) * 0.75).clamp(-0.15, 0.55);
        p.shadows = if mean < 0.36 { 0.28 } else { 0.08 };
        p.highlights = if p_hi > 0.96 { -0.22 } else { 0.0 };
        p.vibrance = 0.22;
        p.sharpen = 0.25;
    }

    /// Renders full-resolution graded, rotated, flipped & cropped image on Vulkan GPU (preserving Alpha!).
    pub fn export_full_res(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut params: GradeParams,
        curve_lut: &CurveLut,
    ) -> Option<RgbaImage> {
        let r90 = (params.rot90.round() as i32).rem_euclid(4);
        let (disp_w, disp_h) = if r90 == 1 || r90 == 3 {
            (self.img_h.max(1), self.img_w.max(1))
        } else {
            (self.img_w.max(1), self.img_h.max(1))
        };

        let crop_w = ((params.crop_x1 - params.crop_x0).clamp(0.02, 1.0) * disp_w as f32)
            .round()
            .max(1.0) as u32;
        let crop_h = ((params.crop_y1 - params.crop_y0).clamp(0.02, 1.0) * disp_h as f32)
            .round()
            .max(1.0) as u32;

        params.export_mode = 1.0;
        params.out_linear = 0.0;
        params.split_enabled = 0.0;
        params.show_original = 0.0;
        params.show_grid = 0.0;
        params.crop_preview = 0.0;
        params.nearest_mode = 0.0;
        params.image_w = self.img_w.max(1) as f32;
        params.image_h = self.img_h.max(1) as f32;
        params.viewport_w = crop_w as f32;
        params.viewport_h = crop_h as f32;

        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.curve_buf, 0, bytemuck::bytes_of(curve_lut));

        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("export_target_tex"),
            size: wgpu::Extent3d {
                width: crop_w,
                height: crop_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bpr = crop_w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("export_staging_buf"),
            size: (padded_bpr as u64) * (crop_h as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("export_encoder"),
        });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("export_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.export_pipeline);
            rpass.set_bind_group(0, &self.render_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(crop_h),
                },
            },
            wgpu::Extent3d {
                width: crop_w,
                height: crop_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);

        let mut pixels = Vec::with_capacity((unpadded_bpr * crop_h) as usize);
        if rx.recv().ok().and_then(|r| r.ok()).is_some() {
            let mapped = slice.get_mapped_range();
            for row in 0..crop_h as usize {
                let start = row * padded_bpr as usize;
                pixels.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
            }
        }
        staging.unmap();
        RgbaImage::from_raw(crop_w, crop_h, pixels)
    }
}

/// Generates a rich HDR-like Sunset + Neon Horizon studio test image on first launch.
pub fn generate_studio_test_image(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    let wf = w as f32;
    let hf = h as f32;
    for y in 0..h {
        let ny = y as f32 / hf;
        for x in 0..w {
            let nx = x as f32 / wf;
            let horizon = 0.58;
            let (mut r, mut g, mut b) = if ny < horizon {
                let t = (ny / horizon).powf(1.4);
                (
                    0.06 + 0.88 * t,
                    0.10 + 0.36 * t + 0.12 * (1.0 - t),
                    0.26 + 0.25 * (1.0 - t) + 0.18 * t,
                )
            } else {
                let t = (ny - horizon) / (1.0 - horizon);
                let wave = ((nx * 42.0 + t * 18.0).sin() * 0.5 + 0.5) * (1.0 - t) * 0.16;
                (
                    0.10 + 0.55 * (1.0 - t) + wave,
                    0.16 + 0.28 * (1.0 - t) + wave * 0.8,
                    0.26 + 0.32 * (1.0 - t) + wave * 1.1,
                )
            };

            let dx = (nx - 0.5) * (wf / hf);
            let dy = ny - 0.44;
            let dist = (dx * dx + dy * dy).sqrt();
            let sun = (1.0 - (dist / 0.16).clamp(0.0, 1.0)).powf(2.4);
            let halo = (1.0 - (dist / 0.48).clamp(0.0, 1.0)).powf(2.0) * 0.45;
            r += sun * 1.15 + halo * 0.9;
            g += sun * 0.92 + halo * 0.45;
            b += sun * 0.65 + halo * 0.25;

            let mtn_h = horizon
                - 0.05
                - 0.08 * (nx * 9.0).sin().abs()
                - 0.04 * (nx * 23.0 + 1.2).cos().abs();
            if ny > mtn_h && ny < horizon + 0.01 {
                r *= 0.14;
                g *= 0.18;
                b *= 0.28;
            }

            if ny > 0.93 && nx > 0.25 && nx < 0.75 {
                let seg = (((nx - 0.25) / 0.5) * 6.0) as i32;
                let patch = match seg {
                    0 => (0.90, 0.22, 0.24),
                    1 => (0.95, 0.68, 0.18),
                    2 => (0.18, 0.80, 0.48),
                    3 => (0.16, 0.75, 0.95),
                    4 => (0.36, 0.42, 0.95),
                    _ => (0.85, 0.32, 0.85),
                };
                r = patch.0;
                g = patch.1;
                b = patch.2;
            }

            img.put_pixel(
                x,
                y,
                image::Rgba([
                    (r.clamp(0.0, 1.0) * 255.0) as u8,
                    (g.clamp(0.0, 1.0) * 255.0) as u8,
                    (b.clamp(0.0, 1.0) * 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    img
}
