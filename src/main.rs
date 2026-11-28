// ============================================================================
// main.rs — VulkanPhoto Studio V2.0
// Real-Time Vulkan Color Lab: Auto-Enhance, Interactive Tone Curve (256-LUT),
// Split Toning, Interactive Crop + Rotate/Flip, Zoom-to-Cursor, Eyedropper,
// Undo/Redo, JSON User Presets & Threaded Thumbnail Filmstrip
// ============================================================================

mod gpu;
mod presets;
mod shaders;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Sense, Stroke, TextureHandle, Vec2};
use eframe::egui_wgpu;
use eframe::wgpu;
use image::imageops::FilterType;
use image::RgbaImage;

use crate::gpu::{generate_studio_test_image, CurveLut, GradeParams, HistogramData, VulkanPhotoGpu};
use crate::presets::{build_curve_lut, EditSnapshot, UserPreset, UserPresetStore};

const PRESET_NAMES: [&str; 7] = [
    "None (Natural)",
    "Kodak Portra",
    "Fuji Velvia",
    "Teal & Orange",
    "Noir B&W",
    "Cyberpunk Neon",
    "Vintage Warm",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum CropAspect {
    Free,
    Square,
    Wide16x9,
    Classic4x3,
    Portrait9x16,
}

impl CropAspect {
    fn label(self) -> &'static str {
        match self {
            Self::Free => "Free",
            Self::Square => "1:1",
            Self::Wide16x9 => "16:9",
            Self::Classic4x3 => "4:3",
            Self::Portrait9x16 => "9:16",
        }
    }

    fn ratio(self) -> Option<f32> {
        match self {
            Self::Free => None,
            Self::Square => Some(1.0),
            Self::Wide16x9 => Some(16.0 / 9.0),
            Self::Classic4x3 => Some(4.0 / 3.0),
            Self::Portrait9x16 => Some(9.0 / 16.0),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CropDragHandle {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    Move,
}

struct ThumbPayload {
    gen_id: u64,
    path: PathBuf,
    w: usize,
    h: usize,
    rgba: Vec<u8>,
}

struct PhotoPaintCallback {
    params: GradeParams,
    curve_lut: CurveLut,
}

impl egui_wgpu::CallbackTrait for PhotoPaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(gpu) = resources.get_mut::<VulkanPhotoGpu>() {
            let mut p = self.params;
            p.out_linear = if gpu.target_is_srgb { 1.0 } else { 0.0 };
            queue.write_buffer(&gpu.uniform_buf, 0, bytemuck::bytes_of(&p));
            queue.write_buffer(&gpu.curve_buf, 0, bytemuck::bytes_of(&self.curve_lut));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(gpu) = resources.get::<VulkanPhotoGpu>() {
            render_pass.set_pipeline(&gpu.render_pipeline);
            render_pass.set_bind_group(0, &gpu.render_bg, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }
}

struct VulkanPhotoApp {
    params: GradeParams,
    curve_points: [f32; 5],
    curve_lut: CurveLut,
    last_grade_hash: Vec<u32>,
    show_controls: bool,
    show_filmstrip: bool,
    crop_mode: bool,
    crop_aspect: CropAspect,
    crop_drag: Option<CropDragHandle>,
    dragging_split: bool,
    dragging_curve_pt: Option<usize>,
    gpu_name: String,
    current_path: Option<PathBuf>,
    current_rgba: Option<RgbaImage>,
    folder_images: Vec<PathBuf>,
    folder_idx: usize,
    img_w: u32,
    img_h: u32,
    histogram: HistogramData,
    hover_pixel: Option<(u32, u32, [u8; 4])>,
    undo_stack: Vec<EditSnapshot>,
    redo_stack: Vec<EditSnapshot>,
    committed_edit: EditSnapshot,
    user_presets: UserPresetStore,
    new_preset_name: String,
    thumbs: HashMap<PathBuf, TextureHandle>,
    thumb_rx: Option<mpsc::Receiver<ThumbPayload>>,
    thumb_gen: Arc<AtomicU64>,
    status_msg: String,
    last_frame: Instant,
    fps_smooth: f32,
}

impl VulkanPhotoApp {
    fn new(cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        apply_studio_theme(&cc.egui_ctx);

        let rs = cc
            .wgpu_render_state
            .as_ref()
            .expect("Vulkan WGPU backend is required");
        let info = rs.adapter.get_info();
        let gpu_name = format!("{} · {:?}", info.name, info.backend);

        let test_img = generate_studio_test_image(1280, 720);
        let gpu = VulkanPhotoGpu::new(&rs.device, &rs.queue, rs.target_format, &test_img);
        let img_w = gpu.img_w;
        let img_h = gpu.img_h;
        let histogram = gpu.histogram.clone();
        rs.renderer.write().callback_resources.insert(gpu);

        let curve_points = [0.0, 0.25, 0.5, 0.75, 1.0];
        let curve_lut = build_curve_lut(&curve_points);
        let params = GradeParams {
            image_w: img_w as f32,
            image_h: img_h as f32,
            ..Default::default()
        };
        let committed_edit = EditSnapshot::from_params(&params, curve_points);

        let mut app = Self {
            params,
            curve_points,
            curve_lut,
            last_grade_hash: Vec::new(),
            show_controls: true,
            show_filmstrip: true,
            crop_mode: false,
            crop_aspect: CropAspect::Free,
            crop_drag: None,
            dragging_split: false,
            dragging_curve_pt: None,
            gpu_name,
            current_path: None,
            current_rgba: Some(test_img),
            folder_images: Vec::new(),
            folder_idx: 0,
            img_w,
            img_h,
            histogram,
            hover_pixel: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            committed_edit,
            user_presets: UserPresetStore::load(),
            new_preset_name: String::new(),
            thumbs: HashMap::new(),
            thumb_rx: None,
            thumb_gen: Arc::new(AtomicU64::new(0)),
            status_msg: "Studio Test Card loaded — Drop any image or click Open".into(),
            last_frame: Instant::now(),
            fps_smooth: 60.0,
        };
        app.last_grade_hash = app.grade_key();

        if let Some(p) = initial_path {
            app.load_image_path(&p, rs);
        }
        app
    }

    fn oriented_dims(&self) -> (f32, f32) {
        let r90 = (self.params.rot90.round() as i32).rem_euclid(4);
        if r90 == 1 || r90 == 3 {
            (self.img_h.max(1) as f32, self.img_w.max(1) as f32)
        } else {
            (self.img_w.max(1) as f32, self.img_h.max(1) as f32)
        }
    }

    fn grade_key(&self) -> Vec<u32> {
        let p = &self.params;
        let mut v = vec![
            p.exposure.to_bits(),
            p.contrast.to_bits(),
            p.highlights.to_bits(),
            p.shadows.to_bits(),
            p.whites.to_bits(),
            p.blacks.to_bits(),
            p.temperature.to_bits(),
            p.tint.to_bits(),
            p.vibrance.to_bits(),
            p.saturation.to_bits(),
            p.sharpen.to_bits(),
            p.bloom.to_bits(),
            p.vignette.to_bits(),
            p.grain.to_bits(),
            p.preset_id.to_bits(),
            p.aces_enabled.to_bits(),
            p.rot90.to_bits(),
            p.flip_h.to_bits(),
            p.flip_v.to_bits(),
            p.split_shadow_hue.to_bits(),
            p.split_shadow_amt.to_bits(),
            p.split_high_hue.to_bits(),
            p.split_high_amt.to_bits(),
            p.crop_x0.to_bits(),
            p.crop_y0.to_bits(),
            p.crop_x1.to_bits(),
            p.crop_y1.to_bits(),
            self.img_w ^ (self.img_h << 16),
        ];
        for cp in self.curve_points {
            v.push(cp.to_bits());
        }
        v
    }

    fn push_undo_if_changed(&mut self) {
        let now = EditSnapshot::from_params(&self.params, self.curve_points);
        if now != self.committed_edit {
            self.undo_stack.push(self.committed_edit.clone());
            if self.undo_stack.len() > 80 {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
            self.committed_edit = now;
        }
    }

    fn undo(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            let cur = EditSnapshot::from_params(&self.params, self.curve_points);
            self.redo_stack.push(cur);
            prev.apply_to(&mut self.params, &mut self.curve_points, true);
            self.curve_lut = build_curve_lut(&self.curve_points);
            self.committed_edit = prev;
            self.status_msg = "Undo applied".into();
        }
    }

    fn redo(&mut self) {
        if let Some(next) = self.redo_stack.pop() {
            let cur = EditSnapshot::from_params(&self.params, self.curve_points);
            self.undo_stack.push(cur);
            next.apply_to(&mut self.params, &mut self.curve_points, true);
            self.curve_lut = build_curve_lut(&self.curve_points);
            self.committed_edit = next;
            self.status_msg = "Redo applied".into();
        }
    }

    fn reset_grading(&mut self) {
        self.push_undo_if_changed();
        let def = EditSnapshot::default();
        def.apply_to(&mut self.params, &mut self.curve_points, true);
        self.curve_lut = build_curve_lut(&self.curve_points);
        self.push_undo_if_changed();
    }

    fn reset_view(&mut self) {
        self.params.zoom = 1.0;
        self.params.pan_x = 0.0;
        self.params.pan_y = 0.0;
    }

    fn reset_crop(&mut self) {
        self.push_undo_if_changed();
        self.params.crop_x0 = 0.0;
        self.params.crop_y0 = 0.0;
        self.params.crop_x1 = 1.0;
        self.params.crop_y1 = 1.0;
        self.push_undo_if_changed();
    }

    fn apply_crop_aspect(&mut self, aspect: CropAspect) {
        self.crop_aspect = aspect;
        let Some(target_r) = aspect.ratio() else {
            return;
        };
        let (dw, dh) = self.oriented_dims();
        let img_r = dw / dh.max(1.0);
        // Normalized crop width/height to achieve target pixel ratio `target_r`
        let (nw, nh) = if target_r > img_r {
            let w = 0.9_f32;
            let h = (w * img_r / target_r).min(0.9);
            (w, h)
        } else {
            let h = 0.9_f32;
            let w = (h * target_r / img_r).min(0.9);
            (w, h)
        };
        self.params.crop_x0 = (0.5 - nw * 0.5).clamp(0.0, 1.0);
        self.params.crop_x1 = (0.5 + nw * 0.5).clamp(0.0, 1.0);
        self.params.crop_y0 = (0.5 - nh * 0.5).clamp(0.0, 1.0);
        self.params.crop_y1 = (0.5 + nh * 0.5).clamp(0.0, 1.0);
        self.push_undo_if_changed();
    }

    fn scan_folder(&mut self, file: &Path) {
        let Some(dir) = file.parent() else { return };
        let same_dir = self
            .folder_images
            .first()
            .and_then(|p| p.parent())
            .map(|p| p == dir)
            .unwrap_or(false);

        if !same_dir {
            self.folder_images.clear();
            self.thumbs.clear();
            if let Ok(rd) = std::fs::read_dir(dir) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_file() {
                        if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                            let e_low = ext.to_ascii_lowercase();
                            if matches!(
                                e_low.as_str(),
                                "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff"
                            ) {
                                self.folder_images.push(p);
                            }
                        }
                    }
                }
            }
            self.folder_images.sort();
            self.spawn_thumb_loader();
        }

        if let Some(pos) = self.folder_images.iter().position(|p| p == file) {
            self.folder_idx = pos;
        }
    }

    fn spawn_thumb_loader(&mut self) {
        let gen_id = self.thumb_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let gen_arc = Arc::clone(&self.thumb_gen);
        let paths = self.folder_images.clone();
        let (tx, rx) = mpsc::channel();
        self.thumb_rx = Some(rx);

        std::thread::spawn(move || {
            for path in paths {
                if gen_arc.load(Ordering::Relaxed) != gen_id {
                    break;
                }
                if let Ok(img) = image::open(&path) {
                    let thumb = img.resize(112, 72, FilterType::Triangle).to_rgba8();
                    let payload = ThumbPayload {
                        gen_id,
                        path,
                        w: thumb.width() as usize,
                        h: thumb.height() as usize,
                        rgba: thumb.into_raw(),
                    };
                    if tx.send(payload).is_err() {
                        break;
                    }
                }
            }
        });
    }

    fn poll_thumbnails(&mut self, ctx: &egui::Context) {
        let cur_gen = self.thumb_gen.load(Ordering::Relaxed);
        let mut loaded = 0;
        if let Some(ref rx) = self.thumb_rx {
            while loaded < 4 {
                match rx.try_recv() {
                    Ok(t) if t.gen_id == cur_gen => {
                        let ci = ColorImage::from_rgba_unmultiplied([t.w, t.h], &t.rgba);
                        let handle = ctx.load_texture(
                            format!("thumb:{}", t.path.display()),
                            ci,
                            egui::TextureOptions::LINEAR,
                        );
                        self.thumbs.insert(t.path, handle);
                        loaded += 1;
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
        }
        if loaded > 0 {
            ctx.request_repaint();
        }
    }

    fn load_image_path(&mut self, path: &Path, rs: &egui_wgpu::RenderState) {
        match image::open(path) {
            Ok(dyn_img) => {
                let rgba = dyn_img.to_rgba8();
                self.img_w = rgba.width();
                self.img_h = rgba.height();
                self.params.image_w = self.img_w as f32;
                self.params.image_h = self.img_h as f32;
                // Reset geometry & crop cleanly for new image
                self.params.rot90 = 0.0;
                self.params.flip_h = 0.0;
                self.params.flip_v = 0.0;
                self.params.straighten_rad = 0.0;
                self.params.crop_x0 = 0.0;
                self.params.crop_y0 = 0.0;
                self.params.crop_x1 = 1.0;
                self.params.crop_y1 = 1.0;
                self.reset_view();
                self.undo_stack.clear();
                self.redo_stack.clear();

                let mut renderer = rs.renderer.write();
                if let Some(gpu) = renderer.callback_resources.get_mut::<VulkanPhotoGpu>() {
                    gpu.upload_image(&rs.device, &rs.queue, &rgba);
                    gpu.update_histogram(&rs.device, &rs.queue, self.params, &self.curve_lut);
                    self.histogram = gpu.histogram.clone();
                }
                self.current_rgba = Some(rgba);
                self.current_path = Some(path.to_path_buf());
                self.scan_folder(path);
                self.committed_edit = EditSnapshot::from_params(&self.params, self.curve_points);
                self.last_grade_hash = self.grade_key();
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image");
                self.status_msg = format!("Loaded {name} ({} x {})", self.img_w, self.img_h);
            }
            Err(err) => {
                self.status_msg = format!("Failed to open image: {err}");
            }
        }
    }

    fn step_folder(&mut self, delta: isize, rs: &egui_wgpu::RenderState) {
        if self.folder_images.is_empty() {
            return;
        }
        let len = self.folder_images.len() as isize;
        let next = (self.folder_idx as isize + delta).rem_euclid(len) as usize;
        let path = self.folder_images[next].clone();
        self.load_image_path(&path, rs);
    }

    /// Maps screen coordinates inside `rect` to oriented image UV `(0..1, 0..1)`.
    fn screen_to_orient_uv(&self, pos: Pos2, rect: Rect) -> (f32, f32) {
        let (dw, dh) = self.oriented_dims();
        let disp_aspect = dw / dh.max(1.0);
        let vp_aspect = rect.width() / rect.height().max(1.0);
        let (sx, sy) = if vp_aspect > disp_aspect {
            (vp_aspect / disp_aspect, 1.0)
        } else {
            (1.0, disp_aspect / vp_aspect)
        };
        let uv_x = (pos.x - rect.left()) / rect.width().max(1.0);
        let uv_y = (pos.y - rect.top()) / rect.height().max(1.0);
        let ox = ((uv_x - 0.5) - self.params.pan_x) / self.params.zoom.max(0.05) * sx + 0.5;
        let oy = ((uv_y - 0.5) - self.params.pan_y) / self.params.zoom.max(0.05) * sy + 0.5;
        (ox, oy)
    }

    /// Maps oriented image UV `(0..1, 0..1)` to screen pixel position inside `rect`.
    fn orient_uv_to_screen(&self, ox: f32, oy: f32, rect: Rect) -> Pos2 {
        let (dw, dh) = self.oriented_dims();
        let disp_aspect = dw / dh.max(1.0);
        let vp_aspect = rect.width() / rect.height().max(1.0);
        let (sx, sy) = if vp_aspect > disp_aspect {
            (vp_aspect / disp_aspect, 1.0)
        } else {
            (1.0, disp_aspect / vp_aspect)
        };
        let uv_x = ((ox - 0.5) / sx) * self.params.zoom + self.params.pan_x + 0.5;
        let uv_y = ((oy - 0.5) / sy) * self.params.zoom + self.params.pan_y + 0.5;
        Pos2::new(
            rect.left() + uv_x * rect.width(),
            rect.top() + uv_y * rect.height(),
        )
    }

    fn sample_hover_pixel(&self, pos: Pos2, rect: Rect) -> Option<(u32, u32, [u8; 4])> {
        let rgba = self.current_rgba.as_ref()?;
        let (mut ox, mut oy) = self.screen_to_orient_uv(pos, rect);
        if ox < 0.0 || ox > 1.0 || oy < 0.0 || oy > 1.0 {
            return None;
        }
        if self.params.flip_h > 0.5 {
            ox = 1.0 - ox;
        }
        if self.params.flip_v > 0.5 {
            oy = 1.0 - oy;
        }
        let r90 = (self.params.rot90.round() as i32).rem_euclid(4);
        let (tx, ty) = match r90 {
            1 => (oy, 1.0 - ox),
            2 => (1.0 - ox, 1.0 - oy),
            3 => (1.0 - oy, ox),
            _ => (ox, oy),
        };
        let px = (tx * self.img_w as f32).floor().clamp(0.0, (self.img_w - 1) as f32) as u32;
        let py = (ty * self.img_h as f32).floor().clamp(0.0, (self.img_h - 1) as f32) as u32;
        Some((px, py, rgba.get_pixel(px, py).0))
    }

    fn copy_to_clipboard(&mut self, rs: &egui_wgpu::RenderState) {
        let img_opt = {
            let renderer = rs.renderer.read();
            renderer
                .callback_resources
                .get::<VulkanPhotoGpu>()
                .and_then(|gpu| gpu.export_full_res(&rs.device, &rs.queue, self.params, &self.curve_lut))
        };
        if let Some(img) = img_opt {
            let (w, h) = (img.width(), img.height());
            match arboard::Clipboard::new() {
                Ok(mut cb) => {
                    let data = arboard::ImageData {
                        width: w as usize,
                        height: h as usize,
                        bytes: std::borrow::Cow::Owned(img.into_raw()),
                    };
                    match cb.set_image(data) {
                        Ok(_) => {
                            self.status_msg =
                                format!("Copied full-res {w}x{h} image to Clipboard!");
                        }
                        Err(e) => self.status_msg = format!("Clipboard error: {e}"),
                    }
                }
                Err(e) => self.status_msg = format!("Clipboard unavailable: {e}"),
            }
        }
    }

    fn export_dialog(&mut self, rs: &egui_wgpu::RenderState) {
        let default_name = self
            .current_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .map(|s| format!("{s}_graded.png"))
            .unwrap_or_else(|| "vulkanphoto_export.png".into());

        if let Some(mut dest) = rfd::FileDialog::new()
            .set_title("Export Full-Resolution Graded Photo")
            .set_file_name(&default_name)
            .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
            .save_file()
        {
            if dest.extension().is_none() {
                dest.set_extension("png");
            }
            let img_opt = {
                let renderer = rs.renderer.read();
                renderer
                    .callback_resources
                    .get::<VulkanPhotoGpu>()
                    .and_then(|gpu| {
                        gpu.export_full_res(&rs.device, &rs.queue, self.params, &self.curve_lut)
                    })
            };
            if let Some(img) = img_opt {
                let (w, h) = (img.width(), img.height());
                match img.save(&dest) {
                    Ok(_) => {
                        self.status_msg = format!("Exported {w}x{h} -> {}", dest.display());
                    }
                    Err(e) => self.status_msg = format!("Save failed: {e}"),
                }
            }
        }
    }

    fn sync_histogram_now(&mut self, rs: &egui_wgpu::RenderState) {
        let cur_hash = self.grade_key();
        if cur_hash != self.last_grade_hash {
            self.last_grade_hash = cur_hash;
            let mut renderer = rs.renderer.write();
            if let Some(gpu) = renderer.callback_resources.get_mut::<VulkanPhotoGpu>() {
                gpu.update_histogram(&rs.device, &rs.queue, self.params, &self.curve_lut);
                self.histogram = gpu.histogram.clone();
            }
        }
    }
}

impl eframe::App for VulkanPhotoApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().max(0.0001);
        self.last_frame = now;
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

        self.poll_thumbnails(ctx);
        let rs = frame.wgpu_render_state().cloned();

        // Commit Undo snapshot cleanly on mouse release after dragging sliders / curve / crop
        if ctx.input(|i| i.pointer.any_released()) {
            self.push_undo_if_changed();
        }

        // Drag & Drop image files directly onto the Vulkan canvas
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if let (Some(path), Some(ref rs)) = (dropped.first(), &rs) {
            self.load_image_path(path, rs);
        }

        // Keyboard shortcuts (ignored while typing a custom preset name)
        let typing_text = ctx.wants_keyboard_input();
        let (
            peek_orig,
            key_prev,
            key_next,
            key_toggle_ui,
            key_filmstrip,
            key_copy,
            key_save,
            key_open,
            key_reset,
            key_undo,
            key_redo,
        ) = if typing_text {
            (false, false, false, false, false, false, false, false, false, false, false)
        } else {
            ctx.input(|i| {
                (
                    i.key_down(egui::Key::Space),
                    i.key_pressed(egui::Key::ArrowLeft),
                    i.key_pressed(egui::Key::ArrowRight),
                    i.key_pressed(egui::Key::H) || i.key_pressed(egui::Key::Tab),
                    i.key_pressed(egui::Key::F) && !i.modifiers.ctrl,
                    i.modifiers.ctrl && i.key_pressed(egui::Key::C),
                    i.modifiers.ctrl && i.key_pressed(egui::Key::S),
                    i.modifiers.ctrl && i.key_pressed(egui::Key::O),
                    i.modifiers.ctrl && i.key_pressed(egui::Key::Num0),
                    i.modifiers.ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                    i.modifiers.ctrl
                        && (i.key_pressed(egui::Key::Y)
                            || (i.modifiers.shift && i.key_pressed(egui::Key::Z))),
                )
            })
        };

        self.params.show_original = if peek_orig { 1.0 } else { 0.0 };
        if key_toggle_ui {
            self.show_controls = !self.show_controls;
        }
        if key_filmstrip {
            self.show_filmstrip = !self.show_filmstrip;
        }
        if key_reset {
            self.reset_view();
        }
        if key_undo {
            self.undo();
        }
        if key_redo {
            self.redo();
        }

        if let Some(ref rs) = rs {
            if key_prev {
                self.step_folder(-1, rs);
            }
            if key_next {
                self.step_folder(1, rs);
            }
            if key_copy {
                self.copy_to_clipboard(rs);
            }
            if key_save {
                self.export_dialog(rs);
            }
            if key_open {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(
                        "Images",
                        &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
                    )
                    .pick_file()
                {
                    self.load_image_path(&p, rs);
                }
            }
        }

        // ── Top Studio Bar ──────────────────────────────────────────────────
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(12, 16, 23))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(28, 37, 52))),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("VULKANPHOTO")
                            .strong()
                            .size(13.5)
                            .color(Color32::from_rgb(56, 189, 248)),
                    );
                    ui.label(
                        egui::RichText::new("V2")
                            .strong()
                            .size(11.0)
                            .color(Color32::from_rgb(245, 158, 11)),
                    );
                    ui.separator();

                    if ui.button("Open").clicked() {
                        if let Some(ref rs) = rs {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter(
                                    "Images",
                                    &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
                                )
                                .pick_file()
                            {
                                self.load_image_path(&p, rs);
                            }
                        }
                    }
                    if ui
                        .add_enabled(!self.folder_images.is_empty(), egui::Button::new("◀"))
                        .clicked()
                    {
                        if let Some(ref rs) = rs {
                            self.step_folder(-1, rs);
                        }
                    }
                    if ui
                        .add_enabled(!self.folder_images.is_empty(), egui::Button::new("▶"))
                        .clicked()
                    {
                        if let Some(ref rs) = rs {
                            self.step_folder(1, rs);
                        }
                    }

                    ui.separator();

                    // One-click GPU Auto-Enhance!
                    if ui
                        .button(
                            egui::RichText::new("Auto")
                                .strong()
                                .color(Color32::from_rgb(52, 211, 153)),
                        )
                        .on_hover_text("Auto-Enhance Exposure/Contrast from GPU Histogram")
                        .clicked()
                    {
                        if let Some(ref rs) = rs {
                            self.push_undo_if_changed();
                            let renderer = rs.renderer.read();
                            if let Some(gpu) = renderer.callback_resources.get::<VulkanPhotoGpu>() {
                                gpu.compute_auto_enhance(&mut self.params);
                            }
                            self.push_undo_if_changed();
                            self.status_msg = "Auto-Enhance applied from GPU Histogram!".into();
                        }
                    }

                    if ui
                        .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo"))
                        .on_hover_text("Ctrl+Z")
                        .clicked()
                    {
                        self.undo();
                    }
                    if ui
                        .add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo"))
                        .on_hover_text("Ctrl+Y")
                        .clicked()
                    {
                        self.redo();
                    }

                    ui.separator();

                    if ui
                        .selectable_label(self.crop_mode, "Crop")
                        .on_hover_text("Interactive Crop & Aspect Lock")
                        .clicked()
                    {
                        self.crop_mode = !self.crop_mode;
                    }
                    if ui.button("90°").on_hover_text("Rotate 90° Clockwise").clicked() {
                        self.push_undo_if_changed();
                        self.params.rot90 = ((self.params.rot90.round() as i32 + 1) % 4) as f32;
                        self.push_undo_if_changed();
                    }
                    if ui
                        .selectable_label(self.params.flip_h > 0.5, "Flip H")
                        .clicked()
                    {
                        self.push_undo_if_changed();
                        self.params.flip_h = if self.params.flip_h > 0.5 { 0.0 } else { 1.0 };
                        self.push_undo_if_changed();
                    }
                    if ui
                        .selectable_label(self.params.flip_v > 0.5, "Flip V")
                        .clicked()
                    {
                        self.push_undo_if_changed();
                        self.params.flip_v = if self.params.flip_v > 0.5 { 0.0 } else { 1.0 };
                        self.push_undo_if_changed();
                    }

                    ui.separator();

                    let mut split_on = self.params.split_enabled > 0.5;
                    if ui.selectable_label(split_on, "Split").clicked() {
                        split_on = !split_on;
                        self.params.split_enabled = if split_on { 1.0 } else { 0.0 };
                    }
                    let mut aces_on = self.params.aces_enabled > 0.5;
                    if ui.selectable_label(aces_on, "ACES").clicked() {
                        aces_on = !aces_on;
                        self.params.aces_enabled = if aces_on { 1.0 } else { 0.0 };
                        self.push_undo_if_changed();
                    }
                    let mut grid_on = self.params.show_grid > 0.5;
                    if ui.selectable_label(grid_on, "Grid").clicked() {
                        grid_on = !grid_on;
                        self.params.show_grid = if grid_on { 1.0 } else { 0.0 };
                    }
                    if ui.selectable_label(self.show_filmstrip, "Strip").clicked() {
                        self.show_filmstrip = !self.show_filmstrip;
                    }
                    if ui.button("Copy").clicked() {
                        if let Some(ref rs) = rs {
                            self.copy_to_clipboard(rs);
                        }
                    }
                    if ui.button("Export").clicked() {
                        if let Some(ref rs) = rs {
                            self.export_dialog(rs);
                        }
                    }
                    if ui
                        .selectable_label(self.show_controls, "Controls")
                        .clicked()
                    {
                        self.show_controls = !self.show_controls;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{:.0} FPS", self.fps_smooth))
                                .monospace()
                                .strong()
                                .color(Color32::from_rgb(52, 211, 153)),
                        );
                        if ui.available_width() > 140.0 {
                            ui.label(
                                egui::RichText::new(&self.gpu_name)
                                    .size(10.5)
                                    .color(Color32::from_rgb(128, 144, 168)),
                            );
                        }
                    });
                });
            });

        // ── Bottom Status Bar (with Live Eyedropper & Clean ASCII Hints) ────
        egui::TopBottomPanel::bottom("bottom_bar")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(12, 16, 23))
                    .inner_margin(egui::Margin::symmetric(12, 5))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(28, 37, 52))),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(&self.status_msg)
                            .size(11.0)
                            .color(Color32::from_rgb(186, 200, 220)),
                    );

                    // Live Pixel Eyedropper readout
                    if let Some((px, py, rgba)) = self.hover_pixel {
                        ui.separator();
                        let (sr, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                        ui.painter().rect_filled(
                            sr,
                            2.0,
                            Color32::from_rgb(rgba[0], rgba[1], rgba[2]),
                        );
                        ui.painter().rect_stroke(
                            sr,
                            2.0,
                            Stroke::new(1.0, Color32::from_rgb(180, 196, 218)),
                            egui::StrokeKind::Inside,
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "({px},{py}) #{:02X}{:02X}{:02X} RGB({},{},{})",
                                rgba[0], rgba[1], rgba[2], rgba[0], rgba[1], rgba[2]
                            ))
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(214, 228, 245)),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(
                                "Scroll: Zoom · Space: Original · H: Zen · F: Strip · Left/Right: Nav",
                            )
                            .size(10.5)
                            .color(Color32::from_rgb(112, 128, 152)),
                        );
                        ui.separator();
                        let (dw, dh) = self.oriented_dims();
                        let cw = ((self.params.crop_x1 - self.params.crop_x0) * dw).round() as u32;
                        let ch = ((self.params.crop_y1 - self.params.crop_y0) * dh).round() as u32;
                        ui.label(
                            egui::RichText::new(format!(
                                "{cw}x{ch} · {:.0}%",
                                self.params.zoom * 100.0
                            ))
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(56, 189, 248)),
                        );
                        if !self.folder_images.is_empty() {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} / {}",
                                    self.folder_idx + 1,
                                    self.folder_images.len()
                                ))
                                .monospace()
                                .size(11.0)
                                .color(Color32::from_rgb(156, 172, 196)),
                            );
                        }
                    });
                });
            });

        // ── Collapsible Bottom Thumbnail Filmstrip ──────────────────────────
        if self.show_filmstrip && !self.folder_images.is_empty() {
            egui::TopBottomPanel::bottom("filmstrip_bar")
                .exact_height(78.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(10, 14, 20))
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(24, 34, 48))),
                )
                .show(ctx, |ui| {
                    let mut clicked_path: Option<PathBuf> = None;
                    egui::ScrollArea::horizontal()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                for (idx, path) in self.folder_images.iter().enumerate() {
                                    let is_active = idx == self.folder_idx;
                                    let size = Vec2::new(84.0, 58.0);
                                    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
                                    let bg = if is_active {
                                        Color32::from_rgb(22, 52, 74)
                                    } else {
                                        Color32::from_rgb(18, 24, 34)
                                    };
                                    ui.painter().rect_filled(rect, 4.0, bg);

                                    if let Some(tex) = self.thumbs.get(path) {
                                        let ts = tex.size_vec2();
                                        let sc = ((rect.width() - 4.0) / ts.x.max(1.0))
                                            .min((rect.height() - 4.0) / ts.y.max(1.0));
                                        let img_rect = Rect::from_center_size(
                                            rect.center(),
                                            ts * sc,
                                        );
                                        ui.painter().image(
                                            tex.id(),
                                            img_rect,
                                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                            Color32::WHITE,
                                        );
                                    } else {
                                        ui.painter().text(
                                            rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            format!("{}", idx + 1),
                                            egui::FontId::monospace(11.0),
                                            Color32::from_rgb(100, 118, 142),
                                        );
                                    }

                                    let border = if is_active {
                                        Stroke::new(2.0, Color32::from_rgb(56, 189, 248))
                                    } else if resp.hovered() {
                                        Stroke::new(1.2, Color32::from_rgb(148, 163, 184))
                                    } else {
                                        Stroke::new(1.0, Color32::from_rgb(32, 44, 62))
                                    };
                                    ui.painter().rect_stroke(
                                        rect,
                                        4.0,
                                        border,
                                        egui::StrokeKind::Inside,
                                    );

                                    let fname = path
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("image");
                                    if resp.on_hover_text(fname).clicked() {
                                        clicked_path = Some(path.clone());
                                    }
                                }
                            });
                        });
                    if let (Some(p), Some(ref rs)) = (clicked_path, &rs) {
                        self.load_image_path(&p, rs);
                    }
                });
        }

        // Sync GPU Compute Histogram BEFORE drawing the SidePanel (0-frame lag!)
        if let Some(ref rs) = rs {
            self.sync_histogram_now(rs);
        }

        // ── Right Studio Grading, Tone Curve, Split Toning & Presets Panel ──
        if self.show_controls {
            egui::SidePanel::right("studio_controls")
                .resizable(false)
                .default_width(284.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(14, 19, 28))
                        .inner_margin(egui::Margin::same(11))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(28, 37, 52))),
                )
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        // 1. Live GPU Compute Histogram
                        ui.label(
                            egui::RichText::new("GPU COMPUTE HISTOGRAM (RGB / LUMA)")
                                .size(10.0)
                                .strong()
                                .color(Color32::from_rgb(56, 189, 248)),
                        );
                        ui.add_space(3.0);
                        draw_histogram_widget(ui, &self.histogram);
                        ui.add_space(8.0);

                        // 2. Interactive 256-LUT Tone Curve
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("TONE CURVE (256-LUT GPU)")
                                    .size(10.0)
                                    .strong()
                                    .color(Color32::from_rgb(56, 189, 248)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Reset").clicked() {
                                        self.push_undo_if_changed();
                                        self.curve_points = [0.0, 0.25, 0.5, 0.75, 1.0];
                                        self.curve_lut = build_curve_lut(&self.curve_points);
                                        self.push_undo_if_changed();
                                    }
                                },
                            );
                        });
                        if draw_tone_curve_widget(
                            ui,
                            &mut self.curve_points,
                            &mut self.dragging_curve_pt,
                        ) {
                            self.curve_lut = build_curve_lut(&self.curve_points);
                        }
                        ui.add_space(8.0);

                        // 3. Crop Controls (shown when Crop Mode is toggled)
                        if self.crop_mode {
                            ui.label(
                                egui::RichText::new("CROP ASPECT RATIO")
                                    .size(10.0)
                                    .strong()
                                    .color(Color32::from_rgb(245, 158, 11)),
                            );
                            ui.horizontal_wrapped(|ui| {
                                for asp in [
                                    CropAspect::Free,
                                    CropAspect::Square,
                                    CropAspect::Wide16x9,
                                    CropAspect::Classic4x3,
                                    CropAspect::Portrait9x16,
                                ] {
                                    if ui
                                        .selectable_label(self.crop_aspect == asp, asp.label())
                                        .clicked()
                                    {
                                        self.apply_crop_aspect(asp);
                                    }
                                }
                                if ui.small_button("Reset Crop").clicked() {
                                    self.reset_crop();
                                }
                            });
                            ui.add_space(8.0);
                        }

                        // 4. Built-in Film Presets
                        ui.label(
                            egui::RichText::new("FILM & CINEMA PRESET")
                                .size(10.0)
                                .strong()
                                .color(Color32::from_rgb(56, 189, 248)),
                        );
                        let mut pid = (self.params.preset_id.round() as usize).min(6);
                        egui::ComboBox::from_id_salt("film_preset_combo")
                            .width(ui.available_width())
                            .selected_text(PRESET_NAMES[pid])
                            .show_ui(ui, |ui| {
                                for (i, name) in PRESET_NAMES.iter().enumerate() {
                                    if ui.selectable_value(&mut pid, i, *name).changed() {
                                        self.push_undo_if_changed();
                                        self.params.preset_id = pid as f32;
                                        self.push_undo_if_changed();
                                    }
                                }
                            });

                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new("LIGHT & TONE")
                                .size(10.0)
                                .strong()
                                .color(Color32::from_rgb(56, 189, 248)),
                        );
                        studio_slider(ui, "Exposure", &mut self.params.exposure, -3.0..=3.0);
                        studio_slider(ui, "Contrast", &mut self.params.contrast, -1.0..=1.0);
                        studio_slider(ui, "Highlights", &mut self.params.highlights, -1.0..=1.0);
                        studio_slider(ui, "Shadows", &mut self.params.shadows, -1.0..=1.0);
                        studio_slider(ui, "Whites", &mut self.params.whites, -1.0..=1.0);
                        studio_slider(ui, "Blacks", &mut self.params.blacks, -1.0..=1.0);

                        ui.add_space(7.0);
                        ui.label(
                            egui::RichText::new("COLOR GRADING")
                                .size(10.0)
                                .strong()
                                .color(Color32::from_rgb(56, 189, 248)),
                        );
                        studio_slider(ui, "Temperature", &mut self.params.temperature, -1.0..=1.0);
                        studio_slider(ui, "Tint", &mut self.params.tint, -1.0..=1.0);
                        studio_slider(ui, "Vibrance", &mut self.params.vibrance, -1.0..=1.0);
                        studio_slider(ui, "Saturation", &mut self.params.saturation, -1.0..=1.0);

                        ui.add_space(7.0);
                        ui.label(
                            egui::RichText::new("SPLIT TONING (SHADOWS / HIGHLIGHTS)")
                                .size(10.0)
                                .strong()
                                .color(Color32::from_rgb(56, 189, 248)),
                        );
                        studio_slider(ui, "Shadow Hue", &mut self.params.split_shadow_hue, 0.0..=1.0);
                        studio_slider(ui, "Shadow Amt", &mut self.params.split_shadow_amt, 0.0..=1.0);
                        studio_slider(ui, "High Hue", &mut self.params.split_high_hue, 0.0..=1.0);
                        studio_slider(ui, "High Amt", &mut self.params.split_high_amt, 0.0..=1.0);

                        ui.add_space(7.0);
                        ui.label(
                            egui::RichText::new("GPU OPTICS & FILM FX")
                                .size(10.0)
                                .strong()
                                .color(Color32::from_rgb(56, 189, 248)),
                        );
                        studio_slider(ui, "Sharpen", &mut self.params.sharpen, 0.0..=1.5);
                        studio_slider(ui, "HDR Bloom", &mut self.params.bloom, 0.0..=1.5);
                        studio_slider(ui, "Vignette", &mut self.params.vignette, 0.0..=1.0);
                        studio_slider(ui, "Film Grain", &mut self.params.grain, 0.0..=1.0);
                        let mut deg = self.params.straighten_rad.to_degrees();
                        if studio_slider(ui, "Straighten°", &mut deg, -45.0..=45.0) {
                            self.params.straighten_rad = deg.to_radians();
                        }

                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new("MY CUSTOM PRESETS (JSON)")
                                .size(10.0)
                                .strong()
                                .color(Color32::from_rgb(56, 189, 248)),
                        );
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.new_preset_name)
                                    .desired_width(155.0)
                                    .hint_text("Preset name..."),
                            );
                            if ui.button("Save").clicked() {
                                let trimmed = self.new_preset_name.trim().to_string();
                                if !trimmed.is_empty() {
                                    let snap =
                                        EditSnapshot::from_params(&self.params, self.curve_points);
                                    self.user_presets
                                        .presets
                                        .retain(|p| !p.name.eq_ignore_ascii_case(&trimmed));
                                    self.user_presets.presets.push(UserPreset {
                                        name: trimmed.clone(),
                                        edit: snap,
                                    });
                                    self.user_presets.save();
                                    self.new_preset_name.clear();
                                    self.status_msg = format!("Saved custom preset '{trimmed}'");
                                }
                            }
                        });

                        let mut apply_preset_idx: Option<usize> = None;
                        let mut delete_preset_idx: Option<usize> = None;
                        for (i, up) in self.user_presets.presets.iter().enumerate() {
                            ui.horizontal(|ui| {
                                if ui.button(&up.name).clicked() {
                                    apply_preset_idx = Some(i);
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("x").clicked() {
                                            delete_preset_idx = Some(i);
                                        }
                                    },
                                );
                            });
                        }
                        if let Some(i) = apply_preset_idx {
                            self.push_undo_if_changed();
                            let name = self.user_presets.presets[i].name.clone();
                            self.user_presets.presets[i].edit.apply_to(
                                &mut self.params,
                                &mut self.curve_points,
                                false,
                            );
                            self.curve_lut = build_curve_lut(&self.curve_points);
                            self.push_undo_if_changed();
                            self.status_msg = format!("Applied preset '{name}'");
                        }
                        if let Some(i) = delete_preset_idx {
                            self.user_presets.presets.remove(i);
                            self.user_presets.save();
                        }

                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            if ui.button("Reset All").clicked() {
                                self.reset_grading();
                            }
                            if ui.button("Reset View").clicked() {
                                self.reset_view();
                            }
                        });
                    });
                });
        }

        // Re-sync histogram immediately if any control changed this frame
        if let Some(ref rs) = rs {
            self.sync_histogram_now(rs);
        }

        // ── Main 120FPS Vulkan Photo Viewport ───────────────────────────────
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(Color32::from_rgb(14, 18, 24)))
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                let resp = ui.allocate_rect(rect, Sense::click_and_drag());

                // Live Pixel Eyedropper under cursor
                self.hover_pixel = if resp.hovered() {
                    ctx.input(|i| i.pointer.hover_pos())
                        .and_then(|pos| self.sample_hover_pixel(pos, rect))
                } else {
                    None
                };

                // Double-click resets Zoom & Pan
                if resp.double_clicked() && !self.crop_mode {
                    self.reset_view();
                }

                // True Zoom-to-Cursor!
                if resp.hovered() {
                    let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        let old_zoom = self.params.zoom;
                        let factor = (scroll * 0.0025).exp();
                        let new_zoom = (old_zoom * factor).clamp(0.1, 16.0);
                        if let Some(mpos) = ctx.input(|i| i.pointer.hover_pos()) {
                            let uv_x = (mpos.x - rect.left()) / rect.width().max(1.0);
                            let uv_y = (mpos.y - rect.top()) / rect.height().max(1.0);
                            let ratio = new_zoom / old_zoom.max(0.05);
                            self.params.pan_x =
                                (uv_x - 0.5) - ((uv_x - 0.5) - self.params.pan_x) * ratio;
                            self.params.pan_y =
                                (uv_y - 0.5) - ((uv_y - 0.5) - self.params.pan_y) * ratio;
                        }
                        self.params.zoom = new_zoom;
                    }
                }

                // Interactive Crop Box / Split Wipe / Pan Handling
                let crop_tl =
                    self.orient_uv_to_screen(self.params.crop_x0, self.params.crop_y0, rect);
                let crop_br =
                    self.orient_uv_to_screen(self.params.crop_x1, self.params.crop_y1, rect);
                let crop_screen = Rect::from_min_max(crop_tl, crop_br);

                if resp.drag_started() {
                    self.crop_drag = None;
                    self.dragging_split = false;

                    if let Some(pos) = resp.interact_pointer_pos() {
                        if self.crop_mode {
                            let hit = 14.0;
                            if pos.distance(crop_screen.left_top()) < hit {
                                self.crop_drag = Some(CropDragHandle::TopLeft);
                            } else if pos.distance(crop_screen.right_top()) < hit {
                                self.crop_drag = Some(CropDragHandle::TopRight);
                            } else if pos.distance(crop_screen.left_bottom()) < hit {
                                self.crop_drag = Some(CropDragHandle::BottomLeft);
                            } else if pos.distance(crop_screen.right_bottom()) < hit {
                                self.crop_drag = Some(CropDragHandle::BottomRight);
                            } else if crop_screen.contains(pos) {
                                self.crop_drag = Some(CropDragHandle::Move);
                            }
                        } else if self.params.split_enabled > 0.5 {
                            let split_px = rect.left() + self.params.split_x * rect.width();
                            self.dragging_split = (pos.x - split_px).abs() < 16.0;
                        }
                    }
                }

                if resp.dragged() {
                    if let Some(handle) = self.crop_drag {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let (ox, oy) = self.screen_to_orient_uv(pos, rect);
                            let ox = ox.clamp(0.0, 1.0);
                            let oy = oy.clamp(0.0, 1.0);
                            let min_sz = 0.05;
                            match handle {
                                CropDragHandle::TopLeft => {
                                    self.params.crop_x0 = ox.min(self.params.crop_x1 - min_sz);
                                    self.params.crop_y0 = oy.min(self.params.crop_y1 - min_sz);
                                }
                                CropDragHandle::TopRight => {
                                    self.params.crop_x1 = ox.max(self.params.crop_x0 + min_sz);
                                    self.params.crop_y0 = oy.min(self.params.crop_y1 - min_sz);
                                }
                                CropDragHandle::BottomLeft => {
                                    self.params.crop_x0 = ox.min(self.params.crop_x1 - min_sz);
                                    self.params.crop_y1 = oy.max(self.params.crop_y0 + min_sz);
                                }
                                CropDragHandle::BottomRight => {
                                    self.params.crop_x1 = ox.max(self.params.crop_x0 + min_sz);
                                    self.params.crop_y1 = oy.max(self.params.crop_y0 + min_sz);
                                }
                                CropDragHandle::Move => {
                                    let d = resp.drag_delta();
                                    let (o1x, o1y) = self.screen_to_orient_uv(pos - d, rect);
                                    let dx = ox - o1x;
                                    let dy = oy - o1y;
                                    let cw = self.params.crop_x1 - self.params.crop_x0;
                                    let ch = self.params.crop_y1 - self.params.crop_y0;
                                    let nx0 = (self.params.crop_x0 + dx).clamp(0.0, 1.0 - cw);
                                    let ny0 = (self.params.crop_y0 + dy).clamp(0.0, 1.0 - ch);
                                    self.params.crop_x0 = nx0;
                                    self.params.crop_x1 = nx0 + cw;
                                    self.params.crop_y0 = ny0;
                                    self.params.crop_y1 = ny0 + ch;
                                }
                            }
                            // Enforce aspect ratio lock while dragging corner handles
                            if handle != CropDragHandle::Move {
                                if let Some(target_r) = self.crop_aspect.ratio() {
                                    let (dw, dh) = self.oriented_dims();
                                    let img_r = dw / dh.max(1.0);
                                    let cw = self.params.crop_x1 - self.params.crop_x0;
                                    let desired_ch = (cw * img_r / target_r).clamp(min_sz, 1.0);
                                    if matches!(
                                        handle,
                                        CropDragHandle::TopLeft | CropDragHandle::TopRight
                                    ) {
                                        self.params.crop_y0 =
                                            (self.params.crop_y1 - desired_ch).max(0.0);
                                    } else {
                                        self.params.crop_y1 =
                                            (self.params.crop_y0 + desired_ch).min(1.0);
                                    }
                                }
                            }
                        }
                    } else if self.dragging_split {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            self.params.split_x =
                                ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.02, 0.98);
                        }
                    } else {
                        let d = resp.drag_delta();
                        self.params.pan_x += d.x / rect.width().max(1.0);
                        self.params.pan_y += d.y / rect.height().max(1.0);
                    }
                }
                if resp.drag_stopped() {
                    self.crop_drag = None;
                    self.dragging_split = false;
                }

                self.params.viewport_w = rect.width().max(1.0);
                self.params.viewport_h = rect.height().max(1.0);
                self.params.nearest_mode = if self.params.zoom >= 4.0 { 1.0 } else { 0.0 };
                self.params.crop_preview = if self.crop_mode { 1.0 } else { 0.0 };

                let cb = egui_wgpu::Callback::new_paint_callback(
                    rect,
                    PhotoPaintCallback {
                        params: self.params,
                        curve_lut: self.curve_lut,
                    },
                );
                ui.painter().add(cb);

                let painter = ui.painter();

                // Interactive Crop Frame + Handles Overlay
                if self.crop_mode {
                    let tl =
                        self.orient_uv_to_screen(self.params.crop_x0, self.params.crop_y0, rect);
                    let br =
                        self.orient_uv_to_screen(self.params.crop_x1, self.params.crop_y1, rect);
                    let cr = Rect::from_min_max(tl, br);
                    painter.rect_stroke(
                        cr,
                        0.0,
                        Stroke::new(2.0, Color32::from_rgb(56, 189, 248)),
                        egui::StrokeKind::Outside,
                    );
                    // Rule of thirds inside crop box
                    let gcol = Color32::from_rgba_unmultiplied(56, 189, 248, 120);
                    for i in 1..3 {
                        let t = i as f32 / 3.0;
                        let gx = cr.left() + cr.width() * t;
                        let gy = cr.top() + cr.height() * t;
                        painter.line_segment(
                            [Pos2::new(gx, cr.top()), Pos2::new(gx, cr.bottom())],
                            Stroke::new(1.0, gcol),
                        );
                        painter.line_segment(
                            [Pos2::new(cr.left(), gy), Pos2::new(cr.right(), gy)],
                            Stroke::new(1.0, gcol),
                        );
                    }
                    // 4 Glowing Corner Handles
                    for pt in [
                        cr.left_top(),
                        cr.right_top(),
                        cr.left_bottom(),
                        cr.right_bottom(),
                    ] {
                        let hr = Rect::from_center_size(pt, Vec2::splat(10.0));
                        painter.rect_filled(hr, 2.0, Color32::from_rgb(56, 189, 248));
                        painter.rect_stroke(
                            hr,
                            2.0,
                            Stroke::new(1.0, Color32::WHITE),
                            egui::StrokeKind::Inside,
                        );
                    }
                }

                // Subtle Before/After corner badges
                if self.params.split_enabled > 0.5 {
                    painter.text(
                        rect.left_top() + Vec2::new(14.0, 12.0),
                        egui::Align2::LEFT_TOP,
                        "ORIGINAL",
                        egui::FontId::monospace(11.0),
                        Color32::from_rgba_unmultiplied(220, 232, 248, 210),
                    );
                    painter.text(
                        rect.right_top() + Vec2::new(-14.0, 12.0),
                        egui::Align2::RIGHT_TOP,
                        "GRADED (VULKAN)",
                        egui::FontId::monospace(11.0),
                        Color32::from_rgb(56, 189, 248),
                    );
                }
            });
    }
}

fn studio_slider(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
) -> bool {
    ui.horizontal(|ui| {
        ui.add_sized([82.0, 18.0], egui::Label::new(label));
        let resp = ui.add(
            egui::Slider::new(value, range)
                .fixed_decimals(2)
                .show_value(true),
        );
        if resp.double_clicked() {
            *value = 0.0;
            return true;
        }
        resp.changed()
    })
    .inner
}

fn draw_tone_curve_widget(
    ui: &mut egui::Ui,
    pts: &mut [f32; 5],
    dragging: &mut Option<usize>,
) -> bool {
    let desired = Vec2::new(ui.available_width(), 96.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click_and_drag());
    let painter = ui.painter();
    let mut changed = false;

    painter.rect_filled(rect, 6.0, Color32::from_rgb(9, 12, 18));
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0, Color32::from_rgb(30, 42, 60)),
        egui::StrokeKind::Inside,
    );

    // Subtle 4x4 grid + identity diagonal
    for q in 1..4 {
        let t = q as f32 / 4.0;
        let gx = rect.left() + rect.width() * t;
        let gy = rect.top() + rect.height() * t;
        let col = Color32::from_rgba_unmultiplied(60, 80, 110, 42);
        painter.line_segment(
            [Pos2::new(gx, rect.top() + 2.0), Pos2::new(gx, rect.bottom() - 2.0)],
            Stroke::new(1.0, col),
        );
        painter.line_segment(
            [Pos2::new(rect.left() + 2.0, gy), Pos2::new(rect.right() - 2.0, gy)],
            Stroke::new(1.0, col),
        );
    }
    painter.line_segment(
        [rect.left_bottom(), rect.right_top()],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(90, 110, 140, 65)),
    );

    let pad = 6.0;
    let inner = rect.shrink(pad);
    let pt_to_screen = |idx: usize, y_val: f32| -> Pos2 {
        let x = inner.left() + (idx as f32 / 4.0) * inner.width();
        let y = inner.bottom() - y_val.clamp(0.0, 1.0) * inner.height();
        Pos2::new(x, y)
    };

    if resp.double_clicked() {
        *pts = [0.0, 0.25, 0.5, 0.75, 1.0];
        *dragging = None;
        changed = true;
    } else {
        if resp.drag_started() {
            if let Some(mpos) = resp.interact_pointer_pos() {
                let mut best = None;
                let mut best_d = 18.0_f32;
                for (i, &yv) in pts.iter().enumerate() {
                    let d = mpos.distance(pt_to_screen(i, yv));
                    if d < best_d {
                        best_d = d;
                        best = Some(i);
                    }
                }
                *dragging = best;
            }
        }
        if resp.dragged() {
            if let (Some(i), Some(mpos)) = (*dragging, resp.interact_pointer_pos()) {
                let ny = ((inner.bottom() - mpos.y) / inner.height().max(1.0)).clamp(0.0, 1.0);
                if (pts[i] - ny).abs() > 1e-4 {
                    pts[i] = ny;
                    changed = true;
                }
            }
        }
        if resp.drag_stopped() {
            *dragging = None;
        }
    }

    // Draw smooth evaluated 256-LUT spline
    let lut = build_curve_lut(pts);
    let mut curve_pts = Vec::with_capacity(64);
    for i in 0..64 {
        let v = lut.data[i][0];
        let x = inner.left() + (i as f32 / 63.0) * inner.width();
        let y = inner.bottom() - v * inner.height();
        curve_pts.push(Pos2::new(x, y));
    }
    painter.add(egui::Shape::line(
        curve_pts,
        Stroke::new(2.0, Color32::from_rgb(56, 189, 248)),
    ));

    // Draw 5 draggable control handles
    for (i, &yv) in pts.iter().enumerate() {
        let p = pt_to_screen(i, yv);
        let active = *dragging == Some(i);
        let r = if active { 5.5 } else { 4.2 };
        painter.circle_filled(p, r, Color32::from_rgb(14, 19, 28));
        painter.circle_stroke(
            p,
            r,
            Stroke::new(
                1.8,
                if active {
                    Color32::from_rgb(245, 158, 11)
                } else {
                    Color32::from_rgb(56, 189, 248)
                },
            ),
        );
    }

    changed
}

fn draw_histogram_widget(ui: &mut egui::Ui, hist: &HistogramData) {
    let desired = Vec2::new(ui.available_width(), 86.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter();

    painter.rect_filled(rect, 6.0, Color32::from_rgb(9, 12, 18));
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0, Color32::from_rgb(30, 42, 60)),
        egui::StrokeKind::Inside,
    );

    for q in 1..4 {
        let gx = rect.left() + rect.width() * (q as f32 / 4.0);
        painter.line_segment(
            [Pos2::new(gx, rect.top() + 2.0), Pos2::new(gx, rect.bottom() - 2.0)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(60, 80, 110, 45)),
        );
    }

    let draw_curve = |bins: &[f32; 256], col: Color32, fill: Color32| {
        let mut pts = Vec::with_capacity(128);
        for i in 0..128 {
            let v = (bins[i * 2] + bins[i * 2 + 1]) * 0.5;
            let x = rect.left() + (i as f32 / 127.0) * rect.width();
            let y = rect.bottom() - 3.0 - v * (rect.height() - 8.0);
            pts.push(Pos2::new(x, y));
            painter.line_segment(
                [Pos2::new(x, rect.bottom() - 2.0), Pos2::new(x, y)],
                Stroke::new((rect.width() / 128.0).max(1.0), fill),
            );
        }
        painter.add(egui::Shape::line(pts, Stroke::new(1.3, col)));
    };

    draw_curve(
        &hist.luma,
        Color32::from_rgba_unmultiplied(210, 224, 240, 160),
        Color32::from_rgba_unmultiplied(210, 224, 240, 32),
    );
    draw_curve(
        &hist.r,
        Color32::from_rgb(248, 113, 113),
        Color32::from_rgba_unmultiplied(248, 113, 113, 45),
    );
    draw_curve(
        &hist.g,
        Color32::from_rgb(52, 211, 153),
        Color32::from_rgba_unmultiplied(52, 211, 153, 45),
    );
    draw_curve(
        &hist.b,
        Color32::from_rgb(56, 189, 248),
        Color32::from_rgba_unmultiplied(56, 189, 248, 45),
    );
}

fn apply_studio_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(14, 19, 28);
    visuals.panel_fill = Color32::from_rgb(14, 19, 28);
    visuals.extreme_bg_color = Color32::from_rgb(9, 12, 18);
    visuals.selection.bg_fill = Color32::from_rgb(24, 96, 138);
    visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(56, 189, 248));
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(24, 32, 46);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(32, 46, 68);
    visuals.widgets.active.bg_fill = Color32::from_rgb(38, 132, 184);
    ctx.set_visuals(visuals);
}

fn main() -> eframe::Result<()> {
    let initial_path = std::env::args().nth(1).map(PathBuf::from);

    let mut wgpu_setup = egui_wgpu::WgpuSetupCreateNew::default();
    wgpu_setup.instance_descriptor.backends = wgpu::Backends::VULKAN;
    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    wgpu_options.wgpu_setup = egui_wgpu::WgpuSetup::CreateNew(wgpu_setup);

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        viewport: egui::ViewportBuilder::default()
            .with_title("VulkanPhoto Studio V2 — Real-Time Vulkan Color Grading Lab")
            .with_inner_size([1340.0, 820.0])
            .with_min_inner_size([920.0, 560.0]),
        ..Default::default()
    };

    eframe::run_native(
        "VulkanPhoto Studio V2",
        options,
        Box::new(move |cc| Ok(Box::new(VulkanPhotoApp::new(cc, initial_path)))),
    )
}
