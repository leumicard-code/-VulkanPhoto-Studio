# -VulkanPhoto-Studio

<img width="260" height="100" alt="Vulkan_100px_Dec16" src="https://github.com/user-attachments/assets/b790726a-282b-4f36-a2f6-e6e92bde55b4" />
<img width="1256" height="1017" alt="image" src="https://github.com/user-attachments/assets/3fb8e714-ce20-469f-b8a9-cd5179825054" />



בטח אחי! הנה **`README.md`** מקצועי, חד ונקי ל-GitHub — פשוט תעתיק, שים את הצילום מסך ב-`assets/screenshot.png`, ותדחוף לריפו! 🚀

```markdown
# VulkanPhoto Studio

![Rust](https://img.shields.io/badge/Rust-Pure_Native-orange?style=flat-square&logo=rust)
![Vulkan](https://img.shields.io/badge/GPU-Vulkan_Compute_%26_Render-red?style=flat-square&logo=vulkan)
![Platform](https://img.shields.io/badge/Linux-Wayland_%7C_X11-blue?style=flat-square&logo=linux)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**VulkanPhoto Studio** is an ultra-fast, lightweight, GPU-accelerated **Photo Viewer & Real-Time Color Grading Lab** for Linux — built in pure Rust and Vulkan.

Designed to sit in the sweet spot between minimal image viewers and heavy photo suites: opens instantaneously, runs at **120+ FPS** even on high-resolution images, and performs all color grading, tone curves, histograms, and full-resolution exports directly on your Vulkan GPU.

![VulkanPhoto Studio Screenshot](assets/screenshot.png)

---

## Highlights

- **Pure Vulkan Render & Compute Pipeline** — All image transforms, lighting, color grading, and optics run non-destructively on the GPU in sub-millisecond frame times.
- **1600% Zoom-to-Cursor & Pixel Inspector** — Silky-smooth scroll zoom locked to your cursor position, automatically switching to crisp nearest-neighbor pixel rendering above 400%.
- **Live Vulkan Compute Histogram (RGB + Luma)** — Real-time 256-bin histogram computed directly on the GPU (`@compute @workgroup_size(16, 16)` with `atomicAdd`) with zero frame lag.
- **One-Click GPU Auto-Enhance** — Analyzes your image's ungraded GPU Luma histogram percentiles to automatically balance Exposure, Contrast, Blacks, Whites, Shadows, and Vibrance.
- **Interactive 256-LUT Tone Curve** — Drag 5 monotone cubic spline control points uploaded directly to a 256-entry GPU Uniform LUT.
- **Studio Color Grading & Film Looks**
  - **Light & Tone:** Linear EV Exposure, Contrast, Highlights, Shadows, Whites, Blacks, **ACES Filmic HDR Tone Mapping**.
  - **Color:** Temperature, Tint, skin-safe Vibrance, Saturation, and **Split Toning** (Shadows & Highlights Hue/Amount).
  - **Built-in Cinema Presets:** *Kodak Portra*, *Fuji Velvia*, *Teal & Orange*, *Noir B&W*, *Cyberpunk Neon*, and *Vintage Warm*.
  - **GPU Optics:** Unsharp Mask Sharpening, 9-tap HDR Bloom/Halation, Vignette, Film Grain, and Straighten (`±45°`).
- **Interactive Crop, Rotate & Flip** — Visual crop overlay with draggable corner handles, aspect ratio locks (`Free`, `1:1`, `16:9`, `4:3`, `9:16`), 90° rotation, and horizontal/vertical flip.
- **True PNG Transparency** — Renders transparent images over a subtle dark studio checkerboard and preserves full alpha transparency on export.
- **Before / After Split Wipe** — Drag a live glowing divider across the canvas at 120 FPS (or hold `Space` to peek at the original image).
- **Live Pixel Eyedropper** — Hover anywhere over the image to inspect exact `(X, Y)`, `#RRGGBB` hex, and `RGB` values in real time.
- **Threaded Thumbnail Filmstrip** — Browse entire folders smoothly with background-decoded thumbnails and zero UI stutter.
- **Undo / Redo & Custom JSON Presets** — Full edit history (`Ctrl+Z` / `Ctrl+Y`) and persistent custom grading presets saved to `~/.config/vulkanphoto-studio/presets.json`.
- **Full-Resolution Offscreen Vulkan Export** — Saves graded, cropped, and rotated images at 100% original resolution (`PNG`, `JPEG`, `WebP`) or copies directly to the system clipboard (`Ctrl+C`).

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl + O` | Open Image (or Drag & Drop onto window) |
| `Left` / `Right` | Previous / Next Image in Folder |
| `Scroll Wheel` | Smooth Zoom-to-Cursor (`10%` – `1600%`) |
| `Left Drag` | Pan Canvas (or drag Split Wipe / Crop handles) |
| `Double Click` | Reset Zoom & Pan (or reset any Slider / Tone Curve) |
| `Space` *(hold)* | Peek Original Ungraded Photo |
| `H` / `Tab` | Toggle Zen Mode (Hide / Show Controls Panel) |
| `F` | Toggle Bottom Thumbnail Filmstrip |
| `Ctrl + Z` / `Ctrl + Y` | Undo / Redo Edit |
| `Ctrl + C` | Copy Full-Res Graded Image to Clipboard |
| `Ctrl + S` | Export Full-Res Graded Image (PNG / JPG / WebP) |
| `Ctrl + 0` | Reset View (`100%`) |

---

## Building from Source

### Requirements
- Rust toolchain (`rustup` / `cargo`)
- A Vulkan-capable GPU & Vulkan driver (`mesa-vulkan-drivers` / RADV / ANV / NVIDIA)

### Build & Run
```bash
git clone https://github.com/leumicard-code/VulkanPhoto-Studio.git
cd VulkanPhoto-Studio
cargo build --release
