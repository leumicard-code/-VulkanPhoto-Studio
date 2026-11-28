// ============================================================================
// shaders.rs — Shared WGSL Color Grading, 256-LUT Tone Curve, Split Toning,
// Alpha Preservation, Crop/Rotate/Flip & Vulkan Compute Histogram
// ============================================================================

const GRADE_COMMON_WGSL: &str = r#"
struct GradeParams {
    exposure: f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,
    whites: f32,
    blacks: f32,
    temperature: f32,
    tint: f32,
    vibrance: f32,
    saturation: f32,
    sharpen: f32,
    bloom: f32,
    vignette: f32,
    grain: f32,
    straighten_rad: f32,
    preset_id: f32,
    aces_enabled: f32,
    split_enabled: f32,
    split_x: f32,
    show_original: f32,
    show_grid: f32,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    viewport_w: f32,
    viewport_h: f32,
    image_w: f32,
    image_h: f32,
    export_mode: f32,
    nearest_mode: f32,
    out_linear: f32,
    rot90: f32,
    flip_h: f32,
    flip_v: f32,
    split_shadow_hue: f32,
    split_shadow_amt: f32,
    split_high_hue: f32,
    split_high_amt: f32,
    crop_x0: f32,
    crop_y0: f32,
    crop_x1: f32,
    crop_y1: f32,
    crop_preview: f32,
    _pad0: f32,
};

struct CurveLut {
    data: array<vec4<f32>, 64>,
};

@group(0) @binding(4) var<uniform> curve_lut: CurveLut;

fn lut_at(idx: u32) -> f32 {
    let v = curve_lut.data[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn sample_curve(x_in: f32) -> f32 {
    let x = clamp(x_in, 0.0, 1.0) * 255.0;
    let i0 = u32(floor(x));
    let i1 = min(i0 + 1u, 255u);
    return mix(lut_at(i0), lut_at(i1), fract(x));
}

fn hue_to_rgb(h: f32) -> vec3<f32> {
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0);
    return clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn orient_to_tex_uv(uv_in: vec2<f32>, p: GradeParams) -> vec2<f32> {
    var u = uv_in;
    if (p.flip_h > 0.5) { u.x = 1.0 - u.x; }
    if (p.flip_v > 0.5) { u.y = 1.0 - u.y; }
    let r = i32(round(p.rot90)) & 3;
    if (r == 1) {
        return vec2<f32>(u.y, 1.0 - u.x);
    } else if (r == 2) {
        return vec2<f32>(1.0 - u.x, 1.0 - u.y);
    } else if (r == 3) {
        return vec2<f32>(1.0 - u.y, u.x);
    }
    return u;
}

fn apply_film_preset(col_in: vec3<f32>, preset: i32) -> vec3<f32> {
    var c = col_in;
    if (preset == 1) {
        c = c * vec3<f32>(1.04, 1.01, 0.96) + vec3<f32>(0.015, 0.01, 0.005);
        let y = luma(c);
        c = mix(vec3<f32>(y), c, 0.94);
    } else if (preset == 2) {
        let y = luma(c);
        c = mix(vec3<f32>(y), c, 1.28);
        c = (c - 0.5) * 1.12 + 0.5;
        c *= vec3<f32>(0.99, 1.03, 1.04);
    } else if (preset == 3) {
        let y = luma(c);
        let shadow_tint = vec3<f32>(0.0, 0.10, 0.14) * (1.0 - smoothstep(0.0, 0.55, y));
        let high_tint = vec3<f32>(0.12, 0.05, -0.04) * smoothstep(0.35, 1.0, y);
        c = clamp(c + shadow_tint + high_tint, vec3<f32>(0.0), vec3<f32>(1.0));
        c = (c - 0.5) * 1.14 + 0.5;
    } else if (preset == 4) {
        let y = dot(c, vec3<f32>(0.30, 0.56, 0.14));
        let bw = clamp((y - 0.5) * 1.32 + 0.5, 0.0, 1.0);
        c = vec3<f32>(bw);
    } else if (preset == 5) {
        let y = luma(c);
        let sh = vec3<f32>(0.07, 0.0, 0.14) * (1.0 - y);
        let hi = vec3<f32>(-0.02, 0.08, 0.12) * smoothstep(0.45, 1.0, y);
        c = clamp(c + sh + hi, vec3<f32>(0.0), vec3<f32>(1.0));
        c = mix(vec3<f32>(y), c, 1.25);
    } else if (preset == 6) {
        c = c * vec3<f32>(1.06, 1.01, 0.88) + vec3<f32>(0.03, 0.02, 0.01);
        c = (c - 0.5) * 0.92 + 0.5;
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn grade_rgba(
    tex_uv: vec2<f32>,
    orient_uv: vec2<f32>,
    tex: texture_2d<f32>,
    samp: sampler,
    p: GradeParams
) -> vec4<f32> {
    let base_rgba = textureSampleLevel(tex, samp, tex_uv, 0.0);
    let base_srgb = base_rgba.rgb;
    var lin = srgb_to_linear(base_srgb);

    // 1. Exposure (linear EV stops)
    lin *= pow(2.0, p.exposure);

    // 2. White Balance (Temperature & Tint)
    let wb = vec3<f32>(
        1.0 + p.temperature * 0.28 + p.tint * 0.08,
        1.0 - p.tint * 0.16,
        1.0 - p.temperature * 0.28 + p.tint * 0.08
    );
    lin = max(lin * wb, vec3<f32>(0.0));

    // 3. GPU HDR Bloom (9-tap bright-pass halation)
    if (p.bloom > 0.001) {
        let texel = vec2<f32>(1.0 / max(p.image_w, 1.0), 1.0 / max(p.image_h, 1.0)) * 3.5;
        var glow = vec3<f32>(0.0);
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let s4 = textureSampleLevel(tex, samp, tex_uv + vec2<f32>(f32(dx), f32(dy)) * texel, 0.0);
                let s = srgb_to_linear(s4.rgb) * s4.a * pow(2.0, p.exposure);
                let bright = max(s - vec3<f32>(0.62), vec3<f32>(0.0));
                glow += bright;
            }
        }
        lin += (glow / 9.0) * p.bloom * 1.45;
    }

    // 4. Optional ACES Filmic Tone Mapping
    if (p.aces_enabled > 0.5) {
        lin = aces_filmic(lin);
    }

    var col = linear_to_srgb(clamp(lin, vec3<f32>(0.0), vec3<f32>(1.0)));

    // 5. Unsharp Mask (GPU Sharpening)
    if (p.sharpen > 0.001) {
        let texel = vec2<f32>(1.0 / max(p.image_w, 1.0), 1.0 / max(p.image_h, 1.0));
        let n = textureSampleLevel(tex, samp, tex_uv + vec2<f32>(0.0, -texel.y), 0.0).rgb;
        let s = textureSampleLevel(tex, samp, tex_uv + vec2<f32>(0.0,  texel.y), 0.0).rgb;
        let e = textureSampleLevel(tex, samp, tex_uv + vec2<f32>( texel.x, 0.0), 0.0).rgb;
        let w = textureSampleLevel(tex, samp, tex_uv + vec2<f32>(-texel.x, 0.0), 0.0).rgb;
        let detail = base_srgb - (n + s + e + w) * 0.25;
        col = clamp(col + detail * p.sharpen * 1.6, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 6. Shadows / Highlights / Blacks / Whites
    let y0 = luma(col);
    col += vec3<f32>(p.shadows * 0.40 * pow(1.0 - y0, 2.0));
    col += vec3<f32>(p.highlights * 0.40 * pow(y0, 2.0));
    col += vec3<f32>(p.blacks * 0.22 * (1.0 - smoothstep(0.0, 0.35, y0)));
    col += vec3<f32>(p.whites * 0.22 * smoothstep(0.65, 1.0, y0));
    col = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));

    // 7. Contrast
    col = clamp((col - 0.5) * (1.0 + p.contrast * 0.85) + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));

    // 8. Interactive 256-Entry GPU Tone Curve LUT!
    col = vec3<f32>(sample_curve(col.r), sample_curve(col.g), sample_curve(col.b));

    // 9. Split Toning (Shadows Tint & Highlights Tint)
    if (p.split_shadow_amt > 0.001 || p.split_high_amt > 0.001) {
        let ys = luma(col);
        let sh_rgb = hue_to_rgb(p.split_shadow_hue) - vec3<f32>(0.5);
        let hi_rgb = hue_to_rgb(p.split_high_hue) - vec3<f32>(0.5);
        let sh_w = (1.0 - smoothstep(0.0, 0.55, ys)) * p.split_shadow_amt * 0.45;
        let hi_w = smoothstep(0.45, 1.0, ys) * p.split_high_amt * 0.45;
        col = clamp(col + sh_rgb * sh_w + hi_rgb * hi_w, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 10. Vibrance & Saturation
    let max_c = max(col.r, max(col.g, col.b));
    let min_c = min(col.r, min(col.g, col.b));
    let vib_amt = p.vibrance * (1.0 - (max_c - min_c));
    let y1 = luma(col);
    col = clamp(mix(vec3<f32>(y1), col, max(0.0, 1.0 + p.saturation + vib_amt)), vec3<f32>(0.0), vec3<f32>(1.0));

    // 11. Built-in Film Presets
    let pid = i32(round(p.preset_id));
    if (pid > 0) {
        col = apply_film_preset(col, pid);
    }

    // 12. Vignette (in oriented space)
    if (p.vignette > 0.001) {
        let d = length((orient_uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.414, 1.414));
        let vig = 1.0 - p.vignette * 0.78 * smoothstep(0.38, 1.28, d);
        col *= max(vig, 0.05);
    }

    // 13. Subtle Film Grain
    if (p.grain > 0.001) {
        let n = (hash12(tex_uv * vec2<f32>(p.image_w, p.image_h)) - 0.5) * p.grain * 0.16;
        col = clamp(col + vec3<f32>(n), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), base_rgba.a);
}
"#;

pub fn render_wgsl() -> String {
    format!(
        "{GRADE_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(0) var t_photo: texture_2d<f32>;
@group(0) @binding(1) var s_linear: sampler;
@group(0) @binding(2) var s_nearest: sampler;
@group(0) @binding(3) var<uniform> p: GradeParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var verts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    let pos2 = verts[vid];
    var out: VsOut;
    out.pos = vec4<f32>(pos2, 0.0, 1.0);
    out.uv = vec2<f32>(pos2.x * 0.5 + 0.5, 0.5 - pos2.y * 0.5);
    return out;
}

fn finalize_output(srgb_col: vec3<f32>, alpha: f32) -> vec4<f32> {
    if (p.out_linear > 0.5) {
        return vec4<f32>(srgb_to_linear(srgb_col), alpha);
    }
    return vec4<f32>(srgb_col, alpha);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let bg_srgb = vec3<f32>(0.055, 0.070, 0.095);
    let r90 = i32(round(p.rot90)) & 3;
    let disp_w = select(p.image_w, p.image_h, (r90 == 1) || (r90 == 3));
    let disp_h = select(p.image_h, p.image_w, (r90 == 1) || (r90 == 3));
    let disp_aspect = disp_w / max(disp_h, 1.0);

    var orient_uv: vec2<f32>;
    if (p.export_mode > 0.5) {
        // Map output UV directly into active crop rectangle
        orient_uv = vec2<f32>(
            mix(p.crop_x0, p.crop_x1, in.uv.x),
            mix(p.crop_y0, p.crop_y1, in.uv.y)
        );
    } else {
        let vp_aspect = p.viewport_w / max(p.viewport_h, 1.0);
        var fit_scale = vec2<f32>(1.0, 1.0);
        if (vp_aspect > disp_aspect) {
            fit_scale = vec2<f32>(vp_aspect / disp_aspect, 1.0);
        } else {
            fit_scale = vec2<f32>(1.0, disp_aspect / vp_aspect);
        }
        let c = ((in.uv - vec2<f32>(0.5, 0.5)) - vec2<f32>(p.pan_x, p.pan_y)) / max(p.zoom, 0.05) * fit_scale;
        orient_uv = c + vec2<f32>(0.5, 0.5);
    }

    // Apply straighten rotation in oriented space
    var sample_orient = orient_uv;
    if (abs(p.straighten_rad) > 0.0001) {
        let c = orient_uv - vec2<f32>(0.5, 0.5);
        let cs = cos(p.straighten_rad);
        let sn = sin(p.straighten_rad);
        let px = vec2<f32>(c.x * disp_aspect, c.y);
        let rx = vec2<f32>(px.x * cs - px.y * sn, px.x * sn + px.y * cs);
        sample_orient = vec2<f32>(rx.x / disp_aspect, rx.y) + vec2<f32>(0.5, 0.5);
    }

    if (sample_orient.x < 0.0 || sample_orient.x > 1.0 || sample_orient.y < 0.0 || sample_orient.y > 1.0) {
        if (p.export_mode > 0.5) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        return finalize_output(bg_srgb, 1.0);
    }

    // Before / After Split Wipe glowing divider
    if (p.export_mode < 0.5 && p.split_enabled > 0.5) {
        let dist_px = abs(in.uv.x - p.split_x) * p.viewport_w;
        if (dist_px < 1.5) {
            return finalize_output(vec3<f32>(0.22, 0.74, 0.97), 1.0);
        }
    }

    let tex_uv = orient_to_tex_uv(sample_orient, p);
    let use_original = p.export_mode < 0.5
        && (p.show_original > 0.5 || (p.split_enabled > 0.5 && in.uv.x < p.split_x));

    var out_rgba: vec4<f32>;
    if (use_original) {
        if (p.nearest_mode > 0.5) {
            out_rgba = textureSampleLevel(t_photo, s_nearest, tex_uv, 0.0);
        } else {
            out_rgba = textureSampleLevel(t_photo, s_linear, tex_uv, 0.0);
        }
    } else {
        if (p.nearest_mode > 0.5) {
            let snapped = (floor(tex_uv * vec2<f32>(p.image_w, p.image_h)) + 0.5)
                / vec2<f32>(p.image_w, p.image_h);
            out_rgba = grade_rgba(snapped, sample_orient, t_photo, s_nearest, p);
        } else {
            out_rgba = grade_rgba(tex_uv, sample_orient, t_photo, s_linear, p);
        }
    }

    // In Export mode: preserve true PNG alpha transparency 100%!
    if (p.export_mode > 0.5) {
        return finalize_output(out_rgba.rgb, out_rgba.a);
    }

    // In Viewport mode: composite transparent PNG pixels over sleek dark studio checkerboard
    var out_col = out_rgba.rgb;
    if (out_rgba.a < 0.999) {
        let px_pos = floor(in.uv * vec2<f32>(p.viewport_w, p.viewport_h) / 10.0);
        let chk = (i32(px_pos.x) + i32(px_pos.y)) & 1;
        let chk_col = select(vec3<f32>(0.09, 0.11, 0.145), vec3<f32>(0.13, 0.16, 0.21), chk == 1);
        out_col = mix(chk_col, out_col, out_rgba.a);
    }

    // Dim outside active crop area when Crop Preview is active (or cropped)
    let is_cropped = (p.crop_x0 > 0.001 || p.crop_y0 > 0.001 || p.crop_x1 < 0.999 || p.crop_y1 < 0.999);
    if (p.crop_preview > 0.5 || is_cropped) {
        let outside = orient_uv.x < p.crop_x0 || orient_uv.x > p.crop_x1
            || orient_uv.y < p.crop_y0 || orient_uv.y > p.crop_y1;
        if (outside) {
            out_col *= select(0.32, 0.38, p.crop_preview > 0.5);
        }
    }

    // Optional Rule-of-Thirds overlay grid
    if (p.show_grid > 0.5) {
        let gx = min(abs(orient_uv.x - 0.333333), abs(orient_uv.x - 0.666667));
        let gy = min(abs(orient_uv.y - 0.333333), abs(orient_uv.y - 0.666667));
        if (gx < 0.0018 || gy < 0.0018) {
            out_col = mix(out_col, vec3<f32>(0.22, 0.74, 0.97), 0.55);
        }
    }

    return finalize_output(out_col, 1.0);
}
"#
    )
}

pub fn histogram_compute_wgsl() -> String {
    format!(
        "{GRADE_COMMON_WGSL}\n{}",
        r#"
@group(0) @binding(0) var t_photo: texture_2d<f32>;
@group(0) @binding(1) var s_linear: sampler;
@group(0) @binding(2) var<uniform> p: GradeParams;
@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>, 1024>;

@compute @workgroup_size(16, 16)
fn cs_histogram(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 512u || gid.y >= 512u) {
        return;
    }
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / 512.0;
    let orient_uv = vec2<f32>(
        mix(p.crop_x0, p.crop_x1, uv.x),
        mix(p.crop_y0, p.crop_y1, uv.y)
    );
    let tex_uv = orient_to_tex_uv(orient_uv, p);
    let rgba = grade_rgba(tex_uv, orient_uv, t_photo, s_linear, p);
    // Skip fully transparent PNG background pixels so histogram reflects actual artwork!
    if (rgba.a < 0.05) {
        return;
    }
    let col = rgba.rgb;
    let y = luma(col);

    let r_bin = u32(clamp(col.r * 255.0, 0.0, 255.0));
    let g_bin = u32(clamp(col.g * 255.0, 0.0, 255.0));
    let b_bin = u32(clamp(col.b * 255.0, 0.0, 255.0));
    let l_bin = u32(clamp(y     * 255.0, 0.0, 255.0));

    atomicAdd(&hist[r_bin], 1u);
    atomicAdd(&hist[256u + g_bin], 1u);
    atomicAdd(&hist[512u + b_bin], 1u);
    atomicAdd(&hist[768u + l_bin], 1u);
}
"#
    )
}
