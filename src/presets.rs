// ============================================================================
// presets.rs — Undo/Redo Edit Snapshots, Tone Curve LUT & JSON User Presets
// ============================================================================

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::gpu::{CurveLut, GradeParams};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditSnapshot {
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
    pub preset_id: usize,
    pub aces_enabled: bool,
    pub rot90: i32,
    pub flip_h: bool,
    pub flip_v: bool,
    pub split_shadow_hue: f32,
    pub split_shadow_amt: f32,
    pub split_high_hue: f32,
    pub split_high_amt: f32,
    pub crop_rect: [f32; 4],   // [x0, y0, x1, y1] in 0..1
    pub curve_points: [f32; 5], // Y values at X = [0.0, 0.25, 0.5, 0.75, 1.0]
}

impl Default for EditSnapshot {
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
            preset_id: 0,
            aces_enabled: false,
            rot90: 0,
            flip_h: false,
            flip_v: false,
            split_shadow_hue: 0.58, // Cool teal/blue default
            split_shadow_amt: 0.0,
            split_high_hue: 0.10,   // Warm golden default
            split_high_amt: 0.0,
            crop_rect: [0.0, 0.0, 1.0, 1.0],
            curve_points: [0.0, 0.25, 0.5, 0.75, 1.0],
        }
    }
}

impl EditSnapshot {
    pub fn from_params(p: &GradeParams, curve_points: [f32; 5]) -> Self {
        Self {
            exposure: p.exposure,
            contrast: p.contrast,
            highlights: p.highlights,
            shadows: p.shadows,
            whites: p.whites,
            blacks: p.blacks,
            temperature: p.temperature,
            tint: p.tint,
            vibrance: p.vibrance,
            saturation: p.saturation,
            sharpen: p.sharpen,
            bloom: p.bloom,
            vignette: p.vignette,
            grain: p.grain,
            straighten_rad: p.straighten_rad,
            preset_id: (p.preset_id.round() as usize).min(6),
            aces_enabled: p.aces_enabled > 0.5,
            rot90: (p.rot90.round() as i32).rem_euclid(4),
            flip_h: p.flip_h > 0.5,
            flip_v: p.flip_v > 0.5,
            split_shadow_hue: p.split_shadow_hue,
            split_shadow_amt: p.split_shadow_amt,
            split_high_hue: p.split_high_hue,
            split_high_amt: p.split_high_amt,
            crop_rect: [p.crop_x0, p.crop_y0, p.crop_x1, p.crop_y1],
            curve_points,
        }
    }

    /// Applies grading/curve/tone fields to `params` (optionally preserving geometry & crop).
    pub fn apply_to(&self, p: &mut GradeParams, curve_out: &mut [f32; 5], include_geometry: bool) {
        p.exposure = self.exposure;
        p.contrast = self.contrast;
        p.highlights = self.highlights;
        p.shadows = self.shadows;
        p.whites = self.whites;
        p.blacks = self.blacks;
        p.temperature = self.temperature;
        p.tint = self.tint;
        p.vibrance = self.vibrance;
        p.saturation = self.saturation;
        p.sharpen = self.sharpen;
        p.bloom = self.bloom;
        p.vignette = self.vignette;
        p.grain = self.grain;
        p.preset_id = self.preset_id as f32;
        p.aces_enabled = if self.aces_enabled { 1.0 } else { 0.0 };
        p.split_shadow_hue = self.split_shadow_hue;
        p.split_shadow_amt = self.split_shadow_amt;
        p.split_high_hue = self.split_high_hue;
        p.split_high_amt = self.split_high_amt;
        *curve_out = self.curve_points;

        if include_geometry {
            p.straighten_rad = self.straighten_rad;
            p.rot90 = self.rot90.rem_euclid(4) as f32;
            p.flip_h = if self.flip_h { 1.0 } else { 0.0 };
            p.flip_v = if self.flip_v { 1.0 } else { 0.0 };
            p.crop_x0 = self.crop_rect[0].clamp(0.0, 0.95);
            p.crop_y0 = self.crop_rect[1].clamp(0.0, 0.95);
            p.crop_x1 = self.crop_rect[2].clamp(p.crop_x0 + 0.05, 1.0);
            p.crop_y1 = self.crop_rect[3].clamp(p.crop_y0 + 0.05, 1.0);
        }
    }
}

/// Builds a smooth, overshoot-free 256-entry 1D GPU LUT from 5 monotone control points.
pub fn build_curve_lut(pts: &[f32; 5]) -> CurveLut {
    let xs = [0.0_f32, 0.25, 0.5, 0.75, 1.0];
    let ys = *pts;

    // Secant slopes between consecutive segments
    let mut d = [0.0_f32; 4];
    for i in 0..4 {
        d[i] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]);
    }

    // Fritsch-Carlson monotone tangents (no ugly ringing/overshoot!)
    let mut m = [0.0_f32; 5];
    m[0] = d[0];
    m[4] = d[3];
    for i in 1..4 {
        if d[i - 1] * d[i] <= 0.0 {
            m[i] = 0.0;
        } else {
            m[i] = 0.5 * (d[i - 1] + d[i]);
        }
    }
    for i in 0..4 {
        if d[i].abs() < 1e-6 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let a = m[i] / d[i];
            let b = m[i + 1] / d[i];
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
    }

    let mut flat = [0.0_f32; 256];
    for (idx, slot) in flat.iter_mut().enumerate() {
        let x = idx as f32 / 255.0;
        let seg = ((x * 4.0).floor() as usize).min(3);
        let h = xs[seg + 1] - xs[seg];
        let t = ((x - xs[seg]) / h).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let val = h00 * ys[seg] + h10 * h * m[seg] + h01 * ys[seg + 1] + h11 * h * m[seg + 1];
        *slot = val.clamp(0.0, 1.0);
    }

    let mut packed = [[0.0_f32; 4]; 64];
    for i in 0..64 {
        packed[i] = [
            flat[i * 4],
            flat[i * 4 + 1],
            flat[i * 4 + 2],
            flat[i * 4 + 3],
        ];
    }
    CurveLut { data: packed }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UserPreset {
    pub name: String,
    pub edit: EditSnapshot,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UserPresetStore {
    pub presets: Vec<UserPreset>,
}

impl UserPresetStore {
    fn store_path() -> PathBuf {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("vulkanphoto-studio")
            .join("presets.json")
    }

    pub fn load() -> Self {
        let path = Self::store_path();
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(store) = serde_json::from_str::<Self>(&raw) {
                return store;
            }
        }
        Self::default()
    }

    pub fn save(&self) {
        let path = Self::store_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let tmp = path.with_extension("json.tmp");
            if fs::write(&tmp, json).is_ok() {
                let _ = fs::rename(&tmp, &path);
            }
        }
    }
}
