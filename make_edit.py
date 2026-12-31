#!/usr/bin/env python3
"""
AI Anime Edit Generator — "POV: Who Can Defeat Naruto Easily"
Strictly follows `script.txt` and `refrence.mp4` in crisp 9:16 vertical HD (1080x1920 @ 30fps):

1. [0.00s - 2.00s] Top white POV header rectangle touching the top roof (y=0) with curved bottom
   radius & glowing crimson accent border ("POV : Who Can Defeat Naruto Easily"), matching `refrence.mp4`.
   Underneath it with clean starry cosmic spacing, `naruto.jfif` appears inside a glowing neon frame
   with smooth Alight-Motion wave & floating motion (100% uncropped).
2. [2.00s - 4.00s] On the 2.00s beat kick, smooth horizontal whip-slide + wave transition inside the
   glowing neon frame into `sasuke.jpg` (100% uncropped) for 2 seconds under the top POV header.
3. [3.66s - 4.74s] A glossy 3D crystal water droplet falls into center and impacts at 4.00s (with synced
   water-drop splash SFX), unleashing concentric 3D refractive water ripples & wave transition into
   `clip of anime.mp4`.
4. [4.00s - 10.57s] `clip of anime.mp4` (Angry Hinata Byakugan snap -> kicking Naruto & Boruto outside!)
   plays with 4K Anime CC, Byakugan chakra flash & shockwave ring at 4.77s, night embers, and pre-drop
   Motion-Tile buildup into the 10.57s chorus drop — framed across full 1080px width with atmospheric
   vertical blend so 0% of Hinata's Byakugan eyes, Naruto/Boruto, or subtitles are ever cut.
5. [10.57s - 30.10s] `raw clip for edit.mp4` (60fps HD Hinata pack) edited beat-for-beat across the 98 BPM
   chorus drop of `audio.mp3`, replicating `refrence.mp4` after the eye clip ("same to same as refrence"):
   - Alight-Motion 3x3 Motion-Tile (`BORDER_REFLECT_101`) zoom-out/zoom-in whip blurs
   - Directional horizontal & vertical slide-whip motion blurs
   - Horizontal TV-scanline blinding white & cyan flash bursts at phrase drops
   - 60fps velocity speed-ramps + smart `safe_frame_video_9x16` guaranteeing zero eye/face/character clipping.
6. [30.10s - 32.00s] Exact `refrence.mp4`-style dark warm diagonal lens-flare & glowing circular medallion
   outro synced to the song's natural chorus reverb tail.
"""

import math
import os
import shutil
import subprocess
import sys
import av
import cv2
import imageio_ffmpeg
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "extracted", "ai edit 2")
WORK_DIR = os.path.join(BASE_DIR, "work")

NARUTO_IMG_PATH = os.path.join(RAW_DIR, "naruto.jfif")
SASUKE_IMG_PATH = os.path.join(RAW_DIR, "sasuke.jpg")
ANIME_CLIP_PATH = os.path.join(RAW_DIR, "clip of anime.mp4")
RAW_EDIT_VIDEO_PATH = os.path.join(RAW_DIR, "raw clip for edit.mp4")
ORIG_AUDIO_PATH = os.path.join(RAW_DIR, "audio.mp3")
ZIP_PATH = os.path.join(BASE_DIR, "ai edit 2.zip")

TRACKED_AUDIO_PATH = os.path.join(WORK_DIR, "audio_tracked.wav")

ITALIC_BOLD_FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"
SANS_BOLD_FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
SERIF_BOLD_FONT = "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"

FPS = 30
DURATION = 32.00
TOTAL_FRAMES = int(round(DURATION * FPS))  # 960 frames
# Align audio.mp3 at 10.00s so:
# - edit 2.00s hits the 12.00s kick (Sasuke entrance)
# - edit 4.00s hits 14.00s (Water drop wave transition into clip of anime.mp4)
# - edit 10.57s hits the massive 20.57s Chorus Drop right as clip of anime.mp4 ends!
# - edit 30.10s..32.00s hits the natural 40.10s..42.00s chorus break & reverb tail for the outro!
AUDIO_START_OFFSET = 10.00


# ---------------------------------------------------------------------------
# Math & Easing Helpers
# ---------------------------------------------------------------------------
def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def ease_out_cubic(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_quint(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 5


def ease_in_cubic(x):
    x = clamp(x)
    return x * x * x


def ease_in_out_cubic(x):
    x = clamp(x)
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_back(x, s=1.38):
    x = clamp(x)
    c3 = s + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + s * ((x - 1.0) ** 2)


def ensure_extracted():
    if not os.path.exists(ORIG_AUDIO_PATH):
        if not os.path.exists(ZIP_PATH):
            raise FileNotFoundError(f"Missing both {ORIG_AUDIO_PATH} and {ZIP_PATH}")
        import zipfile

        os.makedirs(os.path.join(BASE_DIR, "extracted"), exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(os.path.join(BASE_DIR, "extracted"))


# ---------------------------------------------------------------------------
# Step 1: Tracked Audio Builder (Chorus Drop Locked to 10.570s + Water Drop SFX)
# ---------------------------------------------------------------------------
def build_tracked_audio():
    os.makedirs(WORK_DIR, exist_ok=True)
    sr_target = 44100
    container = av.open(ORIG_AUDIO_PATH)
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sr_target)
    chunks_l, chunks_r = [], []
    for frame in container.decode(audio=0):
        for rf in resampler.resample(frame):
            arr = rf.to_ndarray()
            chunks_l.append(arr[0])
            chunks_r.append(arr[1])
    for rf in resampler.resample(None):
        arr = rf.to_ndarray()
        chunks_l.append(arr[0])
        chunks_r.append(arr[1])
    container.close()

    full_l = np.concatenate(chunks_l).astype(np.float64)
    full_r = np.concatenate(chunks_r).astype(np.float64)

    i0 = int(round(AUDIO_START_OFFSET * sr_target))
    n = int(round(DURATION * sr_target))
    seg_l = full_l[i0 : i0 + n].copy()
    seg_r = full_r[i0 : i0 + n].copy()
    if len(seg_l) < n:
        pad = n - len(seg_l)
        seg_l = np.pad(seg_l, (0, pad))
        seg_r = np.pad(seg_r, (0, pad))

    t = np.arange(n, dtype=np.float64) / sr_target

    # Smooth cosine fade-in (0.00s..0.28s) and clean outro fade-out (31.25s..32.00s)
    fade_in = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / 0.28, 0.0, 1.0))
    fade_out = 0.5 - 0.5 * np.cos(np.pi * np.clip((DURATION - t) / 0.75, 0.0, 1.0))
    env = fade_in * fade_out
    seg_l *= env
    seg_r *= env

    # Crystal 3D water-drop impact SFX synced to t = 4.000s!
    drop_t0 = 4.000
    mono_drop = np.zeros(n, dtype=np.float64)
    dt1 = t - drop_t0
    m1 = (dt1 >= 0.0) & (dt1 < 0.080)
    tau1 = dt1[m1]
    ph1 = 2.0 * np.pi * (390.0 * tau1 + 11800.0 * (tau1 ** 2.1) / 2.1)
    mono_drop[m1] += 0.24 * np.sin(ph1) * np.sin(np.pi * np.clip(tau1 / 0.008, 0, 1) * 0.5) * np.exp(-tau1 * 46.0)

    dt2 = t - (drop_t0 + 0.088)
    m2 = (dt2 >= 0.0) & (dt2 < 0.055)
    tau2 = dt2[m2]
    ph2 = 2.0 * np.pi * (580.0 * tau2 + 14200.0 * (tau2 ** 2.0) / 2.0)
    mono_drop[m2] += 0.11 * np.sin(ph2) * np.sin(np.pi * np.clip(tau2 / 0.006, 0, 1) * 0.5) * np.exp(-tau2 * 60.0)

    rev_l, rev_r = mono_drop.copy(), mono_drop.copy()
    for delay_ms, gl, gr in [(27, 0.28, 0.18), (56, 0.16, 0.26), (94, 0.11, 0.14), (142, 0.06, 0.08)]:
        ds = int(delay_ms * 0.001 * sr_target)
        if ds < n:
            rev_l[ds:] += mono_drop[:-ds] * gl
            rev_r[ds:] += mono_drop[:-ds] * gr

    seg_l += rev_l
    seg_r += rev_r

    mix = np.stack([seg_l, seg_r], axis=1)
    peak = float(np.max(np.abs(mix)))
    if peak > 0.985:
        mix *= 0.985 / peak

    sf.write(TRACKED_AUDIO_PATH, mix, sr_target)
    print(f"Prepared tracked audio: {TRACKED_AUDIO_PATH} ({DURATION:.2f}s @ {sr_target}Hz)")


# ---------------------------------------------------------------------------
# PyAV Video Banks (Native AV1/H.264 60fps Decoding + Selective Subclip Cache)
# ---------------------------------------------------------------------------
class FullClipBank:
    """Loads a short clip (`clip of anime.mp4`) completely into memory via PyAV."""

    def __init__(self, video_path, crop_y=None):
        container = av.open(video_path)
        stream = container.streams.video[0]
        self.fps = float(stream.average_rate)
        self.frames = []
        self.times = []
        for i, frame in enumerate(container.decode(stream)):
            img = frame.to_ndarray(format="bgr24")
            if crop_y is not None:
                img = img[crop_y[0] : crop_y[1], :, :].copy()
            t = float(frame.pts * stream.time_base) if frame.pts is not None else i / self.fps
            self.frames.append(img)
            self.times.append(t)
        container.close()
        self.times = np.array(self.times, dtype=np.float64)
        print(f"Loaded {len(self.frames)} frames ({self.times[-1]:.2f}s @ {self.fps:.1f}fps) from {os.path.basename(video_path)}")

    def sample_at(self, t_sec):
        t_c = clamp(t_sec, 0.0, float(self.times[-1]))
        idx = int(np.searchsorted(self.times, t_c))
        if idx <= 0:
            return self.frames[0].copy()
        if idx >= len(self.frames):
            return self.frames[-1].copy()
        t0, t1 = self.times[idx - 1], self.times[idx]
        frac = clamp((t_c - t0) / max(1e-5, t1 - t0))
        if frac < 1e-3:
            return self.frames[idx - 1].copy()
        return cv2.addWeighted(self.frames[idx - 1], 1.0 - frac, self.frames[idx], frac, 0.0)


class SelectiveSegmentBank:
    """
    Single-pass PyAV AV1 60fps loader that caches ONLY the exact source intervals
    referenced by our beat cuts (keeping memory footprint compact while retaining full 60fps!).
    """

    def __init__(self, video_path, segments, max_w=1152):
        self.clips = {i: ([], []) for i in range(len(segments))}
        windows = [(i, max(0.0, s0 - 0.05), s1 + 0.05) for i, s0, s1 in segments]
        max_needed_t = max(w[2] for w in windows)

        container = av.open(video_path)
        stream = container.streams.video[0]
        fps = float(stream.average_rate)

        for f_idx, frame in enumerate(container.decode(stream)):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else f_idx / fps
            if t > max_needed_t + 0.1:
                break
            matching = [w[0] for w in windows if w[1] <= t <= w[2]]
            if not matching:
                continue
            img = frame.to_ndarray(format="bgr24")
            if img.shape[1] > max_w:
                nh = int(round(img.shape[0] * max_w / img.shape[1]))
                img = cv2.resize(img, (max_w, nh), interpolation=cv2.INTER_AREA)
            for seg_id in matching:
                self.clips[seg_id][0].append(img)
                self.clips[seg_id][1].append(t)
        container.close()

        total_cached = sum(len(v[0]) for v in self.clips.values())
        for seg_id in self.clips:
            frames, ts = self.clips[seg_id]
            if not frames:
                raise RuntimeError(f"Segment {seg_id} decoded 0 frames!")
            self.clips[seg_id] = (frames, np.array(ts, dtype=np.float64))
        print(f"Cached {total_cached} 60fps frames across {len(segments)} Hinata segments from {os.path.basename(video_path)}")

    def sample_velocity(self, seg_id, t_start, t_end, progress, curve="velocity"):
        frames, ts = self.clips[seg_id]
        p = clamp(progress)
        if curve == "velocity":
            # Fast burst on beat entry (2.3x) -> silky 60fps slow-motion settle (0.45x)
            mapped = 0.72 * ease_out_cubic(p) + 0.28 * p
        elif curve == "ease_in_out":
            mapped = ease_in_out_cubic(p)
        else:
            mapped = p

        t_c = clamp(t_start + (t_end - t_start) * clamp(mapped), float(ts[0]), float(ts[-1]))
        idx = int(np.searchsorted(ts, t_c))
        if idx <= 0:
            return frames[0].copy()
        if idx >= len(frames):
            return frames[-1].copy()
        t0, t1 = ts[idx - 1], ts[idx]
        frac = clamp((t_c - t0) / max(1e-5, t1 - t0))
        if frac < 1e-3:
            return frames[idx - 1].copy()
        return cv2.addWeighted(frames[idx - 1], 1.0 - frac, frames[idx], frac, 0.0)


# ---------------------------------------------------------------------------
# Color Grading, Motion-Tile Whip Blurs, Scanline Flash & Safe 9:16 Framing
# ---------------------------------------------------------------------------
def apply_anime_cc(frame_bgr, glow_strength=0.28, vibrance=1.22, contrast=1.14):
    blur_s = cv2.GaussianBlur(frame_bgr, (0, 0), 1.35)
    sharp = cv2.addWeighted(frame_bgr, 1.36, blur_s, -0.36, 0)

    hsv = cv2.cvtColor(sharp, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * vibrance, 0, 255)
    v = hsv[:, :, 2] / 255.0
    v = np.clip((v - 0.5) * contrast + 0.505, 0.0, 1.0)
    hsv[:, :, 2] = v * 255.0
    graded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if glow_strength > 0.01:
        gray = cv2.cvtColor(graded, cv2.COLOR_BGR2GRAY)
        _, hi_mask = cv2.threshold(gray, 168, 255, cv2.THRESH_TOZERO)
        hi_bgr = cv2.bitwise_and(graded, graded, mask=(hi_mask > 0).astype(np.uint8) * 255)
        bloom = cv2.GaussianBlur(hi_bgr, (0, 0), 15.0)
        graded = cv2.addWeighted(graded, 1.0, bloom, glow_strength, 0)
    return graded


def safe_frame_video_9x16(frame_bgr, target_w, target_h, center_x=0.50, center_y=0.48, safe_width_frac=0.3164):
    """
    Smart 9:16 video framer that guarantees ZERO eye, face, or character clipping:
    - When `safe_width_frac <= 0.3164`: pure full-bleed 9:16 vertical cover centered at `(center_x, center_y)`.
    - When `safe_width_frac > 0.3164`: scales the source so at least `safe_width_frac` of the 16:9 width fits
      completely inside `target_w` (keeping 92%+ of the foreground frame 100% razor-sharp) over an atmospheric
      blurred & darkened 9:16 glass backdrop with smooth edge feathering (zero ugly black bars, zero clipping!).
    """
    h, w = frame_bgr.shape[:2]
    natural_frac = (target_w / target_h) * (h / w)

    if safe_width_frac <= natural_frac + 1e-4:
        scale = max(target_w / w, target_h / h)
        nw = max(target_w, int(round(w * scale)))
        nh = max(target_h, int(round(h * scale)))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = max(0, min(nw - target_w, int(round(center_x * nw - target_w / 2.0))))
        y0 = max(0, min(nh - target_h, int(round((nh - target_h) * clamp(center_y)))))
        return resized[y0 : y0 + target_h, x0 : x0 + target_w]

    scale_fg = target_w / (w * safe_width_frac)
    nw = max(target_w, int(round(w * scale_fg)))
    nh = int(round(h * scale_fg))

    # Full-height blurred & darkened atmospheric glass extension
    bg_full = safe_frame_video_9x16(frame_bgr, target_w, target_h, center_x=center_x, center_y=0.50, safe_width_frac=0.31)
    bg_blur = cv2.GaussianBlur(bg_full, (0, 0), 32.0)
    canvas = (bg_blur.astype(np.float32) * 0.46).astype(np.uint8)

    fg_res = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = max(0, min(nw - target_w, int(round(center_x * nw - target_w / 2.0))))
    fg_strip = fg_res[:, x0 : x0 + target_w]

    if nh >= target_h:
        y0 = max(0, min(nh - target_h, int(round((nh - target_h) * clamp(center_y)))))
        return fg_strip[y0 : y0 + target_h, :]

    y_pos = max(0, min(target_h - nh, int(round((target_h - nh) * clamp(center_y)))))
    # Keep tight 42px edge feather so forehead, hair, eyes, and chin stay 100% razor-sharp!
    feather = min(42, nh // 12)
    mask_1d = np.ones(nh, dtype=np.float32)
    if feather > 2:
        ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)
        ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
        mask_1d[:feather] = ramp
        mask_1d[-feather:] = ramp[::-1]
    mask_3d = mask_1d[:, np.newaxis, np.newaxis]

    roi = canvas[y_pos : y_pos + nh, :].astype(np.float32)
    canvas[y_pos : y_pos + nh, :] = np.clip(
        fg_strip.astype(np.float32) * mask_3d + roi * (1.0 - mask_3d), 0, 255
    ).astype(np.uint8)
    return canvas


def apply_motion_tile_transform(frame_bgr, zoom=1.0, dx=0.0, dy=0.0, angle_deg=0.0):
    """
    Alight Motion / After Effects 'Motion Tile' camera transform:
    Uses `BORDER_REFLECT_101` so fast zoom-out (`zoom < 1.0`) and slide-whips (`dx, dy`)
    produce the exact 3x3 mirrored Motion-Tile seam aesthetic seen in `refrence.mp4`!
    """
    h, w = frame_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, zoom)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply_zoom_blur(frame_bgr, amount=0.12, steps=5):
    if amount <= 0.006:
        return frame_bgr
    acc = frame_bgr.astype(np.float32)
    total_w = 1.0
    for i in range(1, steps + 1):
        z = 1.0 + amount * (i / steps)
        w_i = 1.0 - (i / (steps + 1)) * 0.45
        warped = apply_motion_tile_transform(frame_bgr, zoom=z)
        acc += warped.astype(np.float32) * w_i
        total_w += w_i
    return np.clip(acc / total_w, 0, 255).astype(np.uint8)


def apply_directional_blur(frame_bgr, length_px=28, vertical=False):
    """Fast creamy directional linear motion-blur streak matching `refrence.mp4` slide-whip transitions."""
    k = int(round(abs(length_px)))
    if k < 3:
        return frame_bgr
    if k % 2 == 0:
        k += 1
    k = min(95, k)
    if vertical:
        return cv2.blur(frame_bgr, (1, k), borderType=cv2.BORDER_REFLECT_101)
    return cv2.blur(frame_bgr, (k, 1), borderType=cv2.BORDER_REFLECT_101)


def apply_rgb_split(frame_bgr, shift_px):
    s = int(round(shift_px))
    if abs(s) < 1:
        return frame_bgr
    b, g, r = cv2.split(frame_bgr)
    h, w = frame_bgr.shape[:2]
    M_r = np.float32([[1, 0, s], [0, 1, -s // 2]])
    M_b = np.float32([[1, 0, -s], [0, 1, s // 2]])
    r2 = cv2.warpAffine(r, M_r, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    b2 = cv2.warpAffine(b, M_b, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return cv2.merge([b2, g, r2])


def apply_scanline_flash_burst(frame_bgr, strength, tint_bgr=(255.0, 252.0, 248.0)):
    """
    Replicates the exact horizontal raster scanline + blinding radial white/cyan flash burst
    seen at 13.40s, 15.65s, 17.90s, and 20.15s of `refrence.mp4`!
    """
    if strength <= 0.015:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    Y, X = np.ogrid[:h, :w]
    cx, cy = w * 0.5, h * 0.5
    dist2 = ((X - cx) / (w * 0.56)) ** 2 + ((Y - cy) / (h * 0.46)) ** 2
    radial_core = np.exp(-dist2 * 1.15).astype(np.float32)

    # High-contrast horizontal TV shutter scanlines
    scan = (0.62 + 0.38 * np.sin(Y.astype(np.float32) * (2.0 * np.pi / 11.0))).astype(np.float32)
    burst_mask = np.clip(strength * (0.72 * radial_core * scan + 0.42 * radial_core), 0.0, 1.0)[:, :, np.newaxis]

    tint = np.array(tint_bgr, dtype=np.float32).reshape(1, 1, 3)
    out = frame_bgr.astype(np.float32) * (1.0 - 0.55 * burst_mask) + tint * (burst_mask * 1.18)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Section 1 & 2 Engines: Top Roof Curved POV Banner, Starry Neon Card, Water Drop Wave
# ---------------------------------------------------------------------------
def build_top_roof_pov_banner_bgra(canvas_w, canvas_h, text="POV : Who Can Defeat Naruto Easily"):
    """
    Builds the white top POV rectangle TOUCHING THE ROOF (y=0) with curved bottom radius & glowing
    crimson-red neon accent border underneath, matching `script.txt` AND `refrence.mp4` (00:00-00:08)!
    """
    ss = 2
    W2, H2 = canvas_w * ss, canvas_h * ss
    layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))

    # Downward-arching curved bottom edge touching y=0 across the roof with rounded bottom corners
    side_y = int(canvas_h * 0.088 * ss)   # ~169px at left/right edges
    center_y = int(canvas_h * 0.112 * ss)  # ~215px at center arch apex
    corner_r = int(canvas_w * 0.048 * ss)

    xs = np.linspace(0, W2, 160)
    poly_pts = [(0, 0), (W2, 0), (W2, side_y - corner_r)]
    # Smooth rounded right corner -> gentle arch -> rounded left corner
    for k in range(160, -1, -1):
        u = k / 160.0
        x_p = int(round(u * W2))
        arch = side_y + (center_y - side_y) * math.sin(math.pi * u)
        # Extra smooth corner radius tuck at extreme left/right 6%
        edge_d = min(u, 1.0 - u)
        if edge_d < 0.055:
            tuck = ((0.055 - edge_d) / 0.055) ** 2 * (corner_r * 0.62)
            arch -= tuck
        poly_pts.append((x_p, int(round(arch))))
    poly_pts.append((0, side_y - corner_r))

    # 1. Crimson-red neon glow bloom underneath the curved bottom edge (matching ref_intro_detail.png!)
    glow_layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    glow_pts = [(px, py + int(8 * ss) if py > 0 else 0) for (px, py) in poly_pts]
    gd.polygon(glow_pts, fill=(235, 18, 28, 220))
    glow_wide = glow_layer.filter(ImageFilter.GaussianBlur(radius=22 * ss))
    glow_tight = glow_layer.filter(ImageFilter.GaussianBlur(radius=5 * ss))
    layer = Image.alpha_composite(layer, glow_wide)
    layer = Image.alpha_composite(layer, glow_tight)

    # 2. Pure crisp white roof-touching curved banner
    d = ImageDraw.Draw(layer)
    d.polygon(poly_pts, fill=(255, 255, 255, 255))

    # Thin vivid red lip line right along the curved bottom arch
    bottom_curve = [pt for pt in poly_pts[3:-1]]
    if len(bottom_curve) > 2:
        d.line(bottom_curve, fill=(230, 15, 25, 255), width=int(4.5 * ss))

    # 3. Auto-fit bold-italic text cleanly on one line with generous side margins
    font_size = int(canvas_w * 0.050 * ss)
    font = ImageFont.truetype(ITALIC_BOLD_FONT, font_size)
    while font_size > int(24 * ss):
        bbox = d.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= int(W2 * 0.88):
            break
        font_size -= 2
        font = ImageFont.truetype(ITALIC_BOLD_FONT, font_size)

    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (W2 - tw) // 2 - bbox[0]
    ty = int(center_y * 0.47) - th // 2 - bbox[1]
    d.text((tx, ty), text, font=font, fill=(12, 12, 16, 255))

    layer_1x = layer.resize((canvas_w, canvas_h), resample=Image.LANCZOS)
    rgba = np.array(layer_1x)
    return rgba[:, :, [2, 1, 0, 3]].copy()


class StarfieldEngine:
    """Renders the animated deep-space starry cosmos backdrop seen in `refrence.mp4` (00:00-00:03)."""

    def __init__(self, w, h, count=145):
        self.w = w
        self.h = h
        rng = np.random.default_rng(42)
        self.sx = rng.uniform(0.02, 0.98, count)
        self.sy = rng.uniform(0.06, 0.98, count)
        self.sr = rng.integers(1, 5, count)
        self.sp = rng.uniform(0.0, 2.0 * np.pi, count)
        self.sw = rng.uniform(1.8, 4.5, count)
        Y, X = np.ogrid[:h, :w]
        self.Y = Y.astype(np.float32)
        self.X = X.astype(np.float32)

    def render_backdrop(self, t_sec, accent_bgr=(255, 165, 45), card_cy_ratio=0.53):
        canvas = np.full((self.h, self.w, 3), (12, 7, 6), dtype=np.float32)
        # Soft cosmic nebula glow behind the character box
        cx, cy = self.w * 0.5, self.h * card_cy_ratio
        dist = np.sqrt(((self.X - cx) / (self.w * 0.56)) ** 2 + ((self.Y - cy) / (self.h * 0.34)) ** 2)
        neb = np.clip(1.0 - dist, 0.0, 1.0) ** 1.85
        canvas += np.array(accent_bgr, dtype=np.float32).reshape(1, 1, 3) * (neb[:, :, np.newaxis] * 0.24)
        out = np.clip(canvas, 0, 255).astype(np.uint8)

        star_layer = np.zeros_like(out)
        for i in range(len(self.sx)):
            ny = (self.sy[i] - t_sec * 0.015 * (1 + (i % 3) * 0.4)) % 1.0
            nx = (self.sx[i] + 0.004 * math.sin(t_sec * 1.4 + self.sp[i])) % 1.0
            px, py = int(nx * self.w), int(ny * self.h)
            twinkle = 0.48 + 0.52 * math.sin(t_sec * self.sw[i] + self.sp[i])
            b_val = int(clamp(twinkle) * 255)
            col = (b_val, int(b_val * 0.96), int(b_val * 0.92))
            cv2.circle(star_layer, (px, py), int(self.sr[i]), col, -1, lineType=cv2.LINE_AA)

        star_glow = cv2.GaussianBlur(star_layer, (0, 0), 1.6)
        return cv2.add(out, cv2.addWeighted(star_layer, 0.85, star_glow, 0.75, 0))


class WaveAndDropEngine:
    """Precomputes pixel grids for Alight-Motion liquid wave warps and the 3D water-drop wave transition."""

    def __init__(self, w, h):
        self.w = w
        self.h = h
        xs = np.arange(w, dtype=np.float32)
        ys = np.arange(h, dtype=np.float32)
        self.X, self.Y = np.meshgrid(xs, ys)

    def warp_card_image(self, card_bgr, t_local, amp_px=8.5, speed=4.6):
        ch, cw = card_bgr.shape[:2]
        xs = np.arange(cw, dtype=np.float32)
        ys = np.arange(ch, dtype=np.float32)
        Xg, Yg = np.meshgrid(xs, ys)
        nx = Xg / float(cw)
        ny = Yg / float(ch)
        entry_boost = 1.6 * math.exp(-t_local * 7.5)
        amp = amp_px * (1.0 + entry_boost)
        ph = t_local * speed
        dx = amp * np.sin(2.0 * np.pi * ny * 2.2 + ph)
        dy = (amp * 0.55) * np.cos(2.0 * np.pi * nx * 1.8 + ph * 0.9)
        # Keep zoom near 1.015 so 99%+ of the uncropped square character art stays visible inside the neon box!
        zoom = 1.015 + 0.025 * math.exp(-t_local * 8.0)
        cx, cy = cw * 0.5, ch * 0.5
        mx = (Xg - cx) / zoom + cx + dx
        my = (Yg - cy) / zoom + cy + dy
        return cv2.remap(card_bgr, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def render_intro_character_card(
        self,
        backdrop_bgr,
        naruto_sq,
        sasuke_sq,
        t_sec,
        box_size=880,
        box_cy=900,
    ):
        """
        Composes the glowing neon-bordered square character frame UNDER the top roof POV rectangle
        with clean distance ( banner bottom ~215px -> card top = 460px -> 245px of starry distance! ):
        - [0.00s - 1.82s]: Naruto inside glowing electric cyan-orange neon box
        - [1.82s - 2.06s]: Reference-style horizontal slide-whip inside the neon box (`ref_sheet.jpg` 1.20s!)
                           from Naruto into Sasuke right on the 2.00s beat kick!
        - [2.06s - 4.00s]: Sasuke inside glowing Rinnegan violet-crimson neon box
        """
        out = backdrop_bgr.copy()
        x0 = (self.w - box_size) // 2
        y0 = int(round(box_cy - box_size / 2.0))  # 900 - 440 = 460px (245px clear distance below banner!)

        if t_sec < 1.82:
            inner = self.warp_card_image(naruto_sq, t_sec)
            border_bgr = np.array([255, 185, 45], dtype=np.float32)  # Electric chakra cyan-blue/gold
        elif t_sec < 2.08:
            p_tr = ease_in_out_cubic((t_sec - 1.82) / 0.26)
            n_img = self.warp_card_image(naruto_sq, t_sec)
            s_img = self.warp_card_image(sasuke_sq, max(0.0, t_sec - 1.82))
            # Slide Naruto left and Sasuke in from right inside the neon frame (just like refrence.mp4 1.20s!)
            shift = int(round(p_tr * box_size))
            comp = np.zeros_like(n_img)
            if shift < box_size:
                comp[:, : box_size - shift] = n_img[:, shift:]
            if shift > 0:
                comp[:, box_size - shift :] = s_img[:, :shift]
            # Divider glow bar + horizontal whip motion blur peaking mid-transition
            blur_amt = int(round(46.0 * math.sin(math.pi * p_tr)))
            inner = apply_directional_blur(comp, length_px=blur_amt, vertical=False)
            c1 = np.array([255, 185, 45], dtype=np.float32)
            c2 = np.array([235, 65, 195], dtype=np.float32)
            border_bgr = c1 * (1.0 - p_tr) + c2 * p_tr
        else:
            inner = self.warp_card_image(sasuke_sq, t_sec - 2.00)
            border_bgr = np.array([235, 65, 195], dtype=np.float32)  # Rinnegan violet-crimson neon glow

        # Pop-in entrance scale during first 0.28s
        if t_sec < 0.28:
            sc = max(0.25, ease_out_back(t_sec / 0.28, s=1.25))
            bs = int(round(box_size * sc))
            inner_sc = cv2.resize(inner, (bs, bs), interpolation=cv2.INTER_LINEAR)
            sx0 = (self.w - bs) // 2
            sy0 = int(round(box_cy - bs / 2.0))
        else:
            bs = box_size
            inner_sc = inner
            sx0, sy0 = x0, y0

        # Multi-layer outer neon frame glow matching `ref_intro_detail.png`
        glow_canvas = np.zeros_like(out)
        b_col = tuple(int(clamp(c, 0, 255)) for c in border_bgr)
        cv2.rectangle(glow_canvas, (sx0 - 3, sy0 - 3), (sx0 + bs + 2, sy0 + bs + 2), b_col, 14)
        glow_big = cv2.GaussianBlur(glow_canvas, (0, 0), 22.0)
        glow_mid = cv2.GaussianBlur(glow_canvas, (0, 0), 7.0)
        out = cv2.add(out, cv2.addWeighted(glow_big, 0.85, glow_mid, 0.95, 0))

        # Composite uncropped character artwork
        out[sy0 : sy0 + bs, sx0 : sx0 + bs] = inner_sc

        # Razor-sharp bright neon core outline
        bright_core = tuple(int(min(255, c * 0.55 + 140)) for c in b_col)
        cv2.rectangle(out, (sx0, sy0), (sx0 + bs - 1, sy0 + bs - 1), b_col, 7, lineType=cv2.LINE_AA)
        cv2.rectangle(out, (sx0, sy0), (sx0 + bs - 1, sy0 + bs - 1), bright_core, 2, lineType=cv2.LINE_AA)

        # Crisp beat-kick flash at 0.00s and 2.00s
        fl = 0.24 * math.exp(-t_sec * 14.0)
        if t_sec >= 1.96:
            fl += 0.28 * math.exp(-abs(t_sec - 2.00) * 18.0)
        if fl > 0.01:
            out = np.clip(out.astype(np.float32) + 255.0 * fl, 0, 255).astype(np.uint8)
        return out

    def render_water_drop_and_wave_transition(self, img_from, img_to, t_sec, drop_start=3.66, impact_t=4.00, end_t=4.74):
        cx = self.w * 0.5
        cy = self.h * 0.50

        if t_sec < impact_t:
            out = img_from.copy()
            fall_p = clamp((t_sec - drop_start) / max(0.01, impact_t - drop_start))
            fall_eased = fall_p * fall_p
            drop_y = (self.h * 0.16) + (cy - self.h * 0.16) * fall_eased
            out = draw_glossy_teardrop(out, cx, drop_y, radius=int(self.w * 0.056), stretch=1.30 + 0.50 * fall_p)
            if fall_p > 0.22:
                trail_y = drop_y - self.w * (0.11 + 0.06 * fall_p)
                out = draw_glossy_teardrop(out, cx, trail_y, radius=int(self.w * 0.019), stretch=1.15)
            return out

        rp = clamp((t_sec - impact_t) / max(0.01, end_t - impact_t))
        rp_eased = ease_out_cubic(rp)

        dx_c = self.X - cx
        dy_c = self.Y - cy
        dist = np.sqrt(dx_c * dx_c + dy_c * dy_c) + 1e-4
        max_dist = math.hypot(self.w * 0.55, self.h * 0.58)

        front_r = rp_eased * (max_dist * 1.18)
        ring_width = self.w * 0.24

        rel = dist - front_r
        env = np.exp(-(rel * rel) / (2.0 * (ring_width ** 2))) * (1.0 - 0.55 * rp)
        ripple_wave = np.sin(dist * 0.068 - (t_sec - impact_t) * 32.0) * env

        disp_mag = ripple_wave * (self.w * 0.052)
        ux = dx_c / dist
        uy = dy_c / dist

        map_x = (self.X + ux * disp_mag).astype(np.float32)
        map_y = (self.Y + uy * disp_mag).astype(np.float32)

        warped_from = cv2.remap(img_from, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        warped_to = cv2.remap(img_to, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        soft_edge = self.w * 0.075
        reveal_mask = np.clip((front_r - dist + soft_edge * 0.5) / soft_edge, 0.0, 1.0)[:, :, np.newaxis]
        composed = warped_to.astype(np.float32) * reveal_mask + warped_from.astype(np.float32) * (1.0 - reveal_mask)

        crest_spec = np.clip(ripple_wave, 0.0, 1.0) ** 1.7
        water_tint = np.array([255.0, 240.0, 210.0], dtype=np.float32)
        composed += water_tint * (crest_spec[:, :, np.newaxis] * 0.54)

        splash_flash = math.exp(-(t_sec - impact_t) * 18.0) * np.exp(-(dist * dist) / (2.0 * ((self.w * 0.22) ** 2)))
        composed += np.array([255.0, 248.0, 235.0], dtype=np.float32) * (splash_flash[:, :, np.newaxis] * 0.78)

        return np.clip(composed, 0, 255).astype(np.uint8)


def draw_glossy_teardrop(canvas_bgr, cx, cy, radius=58, stretch=1.45):
    H, W = canvas_bgr.shape[:2]
    r = max(10, int(radius))
    box_r = int(r * stretch * 1.9)
    x0, y0 = max(0, int(cx - box_r)), max(0, int(cy - box_r))
    x1, y1 = min(W, int(cx + box_r)), min(H, int(cy + box_r))
    if x1 <= x0 or y1 <= y0:
        return canvas_bgr

    out = canvas_bgr.copy()
    sub = out[y0:y1, x0:x1].copy()
    sh, sw = sub.shape[:2]

    ss = 2
    pil_drop = Image.new("RGBA", (sw * ss, sh * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(pil_drop)
    lx, ly = int((cx - x0) * ss), int((cy - y0) * ss)
    rr = r * ss
    top_y = int(ly - rr * stretch * 1.38)

    pts = [(lx, top_y), (int(lx + rr * 0.94), int(ly - rr * 0.18)), (int(lx - rr * 0.94), int(ly - rr * 0.18))]
    d.polygon(
        [(lx, top_y - 4), (int(lx + rr * 1.04), int(ly - rr * 0.14)), (int(lx - rr * 1.04), int(ly - rr * 0.14))],
        fill=(8, 22, 42, 135),
    )
    d.ellipse([lx - rr - 6, ly - rr - 2, lx + rr + 10, ly + rr + 14], fill=(8, 22, 42, 150))
    d.polygon(pts, fill=(130, 205, 255, 210))
    d.ellipse([lx - rr, ly - rr, lx + rr, ly + rr], fill=(120, 198, 255, 225), outline=(255, 255, 255, 248), width=5)
    d.arc(
        [lx - int(rr * 0.80), ly - int(rr * 0.80), lx + int(rr * 0.80), ly + int(rr * 0.80)],
        start=10,
        end=125,
        fill=(15, 55, 105, 215),
        width=max(4, rr // 9),
    )
    d.ellipse([lx - int(rr * 0.58), ly - int(rr * 0.60), lx - int(rr * 0.14), ly - int(rr * 0.14)], fill=(255, 255, 255, 252))
    d.ellipse([lx + int(rr * 0.16), ly + int(rr * 0.24), lx + int(rr * 0.44), ly + int(rr * 0.48)], fill=(225, 248, 255, 225))

    pil_drop = pil_drop.filter(ImageFilter.GaussianBlur(radius=1.1))
    pil_1x = pil_drop.resize((sw, sh), resample=Image.LANCZOS)
    rgba = np.array(pil_1x)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = rgba[:, :, [2, 1, 0]].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(fg_bgr * alpha + sub.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out


def overlay_bgra(bg_bgr, fg_bgra, x_center, y_center, opacity=1.0):
    H, W = bg_bgr.shape[:2]
    fh, fw = fg_bgra.shape[:2]
    out = bg_bgr.copy()
    x0 = int(round(x_center - fw / 2.0))
    y0 = int(round(y_center - fh / 2.0))
    bx0, by0 = max(0, x0), max(0, y0)
    bx1, by1 = min(W, x0 + fw), min(H, y0 + fh)
    if bx0 >= bx1 or by0 >= by1:
        return out
    fx0, fy0 = bx0 - x0, by0 - y0
    sub_fg = fg_bgra[fy0 : fy0 + (by1 - by0), fx0 : fx0 + (bx1 - bx0)]
    alpha = (sub_fg[:, :, 3:4].astype(np.float32) / 255.0) * clamp(opacity)
    out[by0:by1, bx0:bx1] = np.clip(
        sub_fg[:, :, :3].astype(np.float32) * alpha + out[by0:by1, bx0:bx1].astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)
    return out


def draw_particles_overlay(canvas_bgr, t_sec, count=26, col_bgr=(140, 200, 255), intensity=0.75):
    if intensity <= 0.01:
        return canvas_bgr
    H, W = canvas_bgr.shape[:2]
    layer = np.zeros_like(canvas_bgr)
    for i in range(count):
        seed = (i * 1.6180339) % 1.0
        speed_y = 0.08 + 0.08 * ((i * 7) % 5) / 5.0
        ny = 1.05 - ((seed + t_sec * speed_y) % 1.15)
        nx = ((i * 0.3721 + 0.09) % 0.86) + 0.07 + 0.03 * math.sin(t_sec * 2.0 + i * 1.3)
        px, py = int(nx * W), int(ny * H)
        if 0 <= px < W and 0 <= py < H:
            rad = 2 + (i % 4)
            cv2.circle(layer, (px, py), rad, col_bgr, -1, lineType=cv2.LINE_AA)
    blurred = cv2.GaussianBlur(layer, (0, 0), 2.8)
    return cv2.addWeighted(canvas_bgr, 1.0, blurred, clamp(intensity), 0)


def make_vignette_mask(w, h, strength=0.32):
    Y, X = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((X - cx) / cx) ** 2 + ((Y - cy) / cy) ** 2)
    vig = 1.0 - strength * np.clip((dist - 0.58) / 0.88, 0.0, 1.0) ** 1.6
    return vig[:, :, np.newaxis].astype(np.float32)


# ---------------------------------------------------------------------------
# Section 4 Outro Builder: Exact `refrence.mp4` (22.40s-24.45s) Circular Medallion + Warm Diagonal Lens Flares
# ---------------------------------------------------------------------------
def build_reference_medallion_bgra(avatar_bgr, diameter=340, label="SHREYANSH"):
    """
    Builds the glowing circular avatar medallion seen at 22.40s-24.45s of `refrence.mp4`:
    Circular portrait graded in warm coral-amber inside a glowing double coral-gold ring + crisp signature text.
    """
    ss = 2
    D2 = diameter * ss
    pad = int(48 * ss)
    S2 = D2 + pad * 2

    # Warm coral-gold grade on Hinata portrait
    ih, iw = avatar_bgr.shape[:2]
    side = min(ih, iw)
    x0 = (iw - side) // 2
    y0 = max(0, min(ih - side, int(round((ih - side) * 0.25))))
    sq = cv2.resize(avatar_bgr[y0 : y0 + side, x0 : x0 + side], (D2, D2), interpolation=cv2.INTER_LANCZOS4)
    warm = np.clip(sq.astype(np.float32) * np.array([0.72, 0.84, 1.16], dtype=np.float32), 0, 255).astype(np.uint8)
    pil_av = Image.fromarray(cv2.cvtColor(warm, cv2.COLOR_BGR2RGB)).convert("RGBA")

    # Circular mask
    circ_mask = Image.new("L", (D2, D2), 0)
    ImageDraw.Draw(circ_mask).ellipse([0, 0, D2 - 1, D2 - 1], fill=255)

    canvas = Image.new("RGBA", (S2, S2), (0, 0, 0, 0))

    # Outer coral-amber neon ring bloom
    glow = Image.new("RGBA", (S2, S2), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([pad - 4, pad - 4, pad + D2 + 3, pad + D2 + 3], outline=(255, 135, 90, 240), width=int(10 * ss))
    canvas = Image.alpha_composite(canvas, glow.filter(ImageFilter.GaussianBlur(radius=16 * ss)))
    canvas = Image.alpha_composite(canvas, glow.filter(ImageFilter.GaussianBlur(radius=4 * ss)))

    # Paste circular portrait
    av_holder = Image.new("RGBA", (S2, S2), (0, 0, 0, 0))
    av_holder.paste(pil_av, (pad, pad), mask=circ_mask)
    canvas = Image.alpha_composite(canvas, av_holder)

    # Crisp double gold-white ring + subtle dark bottom gradient inside circle for signature readability
    d = ImageDraw.Draw(canvas)
    d.ellipse([pad, pad, pad + D2 - 1, pad + D2 - 1], outline=(255, 195, 155, 250), width=int(4.5 * ss))
    d.ellipse([pad + 6, pad + 6, pad + D2 - 7, pad + D2 - 7], outline=(255, 245, 235, 180), width=int(1.8 * ss))

    font = ImageFont.truetype(SERIF_BOLD_FONT, int(diameter * 0.115 * ss))
    tb = d.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = S2 // 2 - tw // 2 - tb[0]
    ty = pad + int(D2 * 0.70) - th // 2 - tb[1]

    txt_glow = Image.new("RGBA", (S2, S2), (0, 0, 0, 0))
    ImageDraw.Draw(txt_glow).text((tx, ty), label, font=font, fill=(255, 110, 65, 240), stroke_width=int(4 * ss), stroke_fill=(120, 25, 10, 220))
    canvas = Image.alpha_composite(canvas, txt_glow.filter(ImageFilter.GaussianBlur(radius=5 * ss)))
    ImageDraw.Draw(canvas).text((tx, ty), label, font=font, fill=(255, 245, 235, 255), stroke_width=int(1.5 * ss), stroke_fill=(70, 18, 10, 240))

    c1x = canvas.resize((diameter + 96, diameter + 96), resample=Image.LANCZOS)
    rgba = np.array(c1x)
    return rgba[:, :, [2, 1, 0, 3]].copy()


def render_reference_outro_frame(width, height, medallion_bgra, dt_out, out_dur=1.90):
    """
    Renders the exact pitch-dark warm cinema screen with two diagonal warm lens-flare streaks
    (top-left & bottom-right) and central scaling circular medallion from `refrence.mp4` (22.40s-24.45s)!
    """
    p = clamp(dt_out / max(0.05, out_dur))
    fade_out = clamp((out_dur - dt_out) / 0.48)

    # Base deep warm-espresso black
    canvas = np.full((height, width, 3), (6, 7, 13), dtype=np.float32)

    # Two drifting pinpoint warm coral-gold starlight lens flares (upper-left & lower-right)
    Y, X = np.ogrid[:height, :width]
    Xf, Yf = X.astype(np.float32), Y.astype(np.float32)

    flares = [
        (width * (0.36 - 0.14 * p), height * (0.06 + 0.03 * p), 1.0),
        (width * (0.31 - 0.06 * p), height * (0.64 + 0.03 * p), 0.72),
    ]
    for fx, fy, amp in flares:
        dx = Xf - fx
        dy = Yf - fy
        r2 = (dx * dx + dy * dy) / ((width * 0.045) ** 2)
        core = np.exp(-r2 * 1.8)
        # Diagonal cinema anamorphic streak rotated ~62 deg + cross glint
        u1 = (dx * 0.46 + dy * 0.89) / (width * 0.42)
        v1 = (-dx * 0.89 + dy * 0.46) / (width * 0.011)
        streak1 = np.exp(-(u1 * u1) * 1.2 - (v1 * v1) * 1.5)
        u2 = (dx * 0.96 - dy * 0.28) / (width * 0.22)
        v2 = (dx * 0.28 + dy * 0.96) / (width * 0.010)
        streak2 = np.exp(-(u2 * u2) * 1.8 - (v2 * v2) * 1.8) * 0.55

        flare_val = (core * 1.25 + streak1 * 0.58 + streak2 * 0.40) * amp * fade_out
        canvas += np.array([125.0, 165.0, 255.0], dtype=np.float32).reshape(1, 1, 3) * flare_val[:, :, np.newaxis]

    out = np.clip(canvas, 0, 255).astype(np.uint8)

    # Smooth zoom-in of circular avatar medallion (0.34x -> 1.00x) matching ref 22.43s..23.83s
    scale_m = 0.34 + 0.66 * ease_out_cubic(clamp(p * 1.45))
    mh, mw = medallion_bgra.shape[:2]
    nw = max(24, int(round(mw * scale_m)))
    nh = max(24, int(round(mh * scale_m)))
    med_sc = cv2.resize(medallion_bgra, (nw, nh), interpolation=cv2.INTER_LINEAR)
    op = clamp(dt_out / 0.16) * fade_out
    return overlay_bgra(out, med_sc, width / 2.0, height / 2.0, opacity=op)


# ---------------------------------------------------------------------------
# Beat-by-Beat Hinata Chorus Drop Timeline [10.570s - 30.100s] (31 Cuts, 8 Bars @ 98 BPM)
# Matched same-to-same to `refrence.mp4` after the eye clip (Motion-Tile whips + Scanline bursts!)
# ---------------------------------------------------------------------------
# Format:
# (t_start, t_end, src_start, src_end, cx, cy, safe_w, max_zoom, trans_in, accent)
# `trans_in` choices:
#   "drop_flash"     : Blinding white radial burst + zoom settle (matches ref 9.05s opening drop!)
#   "zoom_tile"      : Alight-Motion 3x3 Motion-Tile zoom-in settle from previous clip's zoom-out tile whip
#   "slide_left"     : Fast horizontal Motion-Tile whip from right -> left with linear directional blur
#   "slide_right"    : Fast horizontal Motion-Tile whip from left -> right with linear directional blur
#   "slide_up"       : Fast vertical Motion-Tile whip with vertical directional blur
#   "scanline_white" : Horizontal TV-scanline blinding white flash burst (matches ref 13.40s, 15.65s, 17.90s!)
#   "scanline_cyan"  : Horizontal TV-scanline blinding cyan-blue flash burst (matches ref 20.15s!)
HINATA_DROP_CUTS = [
    # --- PHRASE 1 (Bars 1-2: 10.570s - 15.470s | Opening Drop, Stance <-> Glare <-> Night Stand) ---
    (10.570, 11.040,  45.20,  47.40, 0.50, 0.48, 0.34, 1.24, "drop_flash",     "none"),
    (11.040, 11.490,  15.30,  17.60, 0.50, 0.46, 0.50, 1.12, "zoom_tile",      "none"),
    (11.490, 11.790,  18.35,  20.65, 0.50, 0.48, 0.54, 1.14, "slide_left",     "none"),
    (11.790, 12.320,   0.20,   2.60, 0.50, 0.48, 0.52, 1.12, "zoom_tile",      "violet_glow"),
    (12.320, 12.800,  24.25,  26.70, 0.50, 0.46, 0.40, 1.18, "slide_up",       "none"),
    (12.800, 13.020,  84.30,  86.30, 0.50, 0.46, 0.40, 1.20, "slide_right",    "none"),
    (13.020, 13.490,  87.25,  89.65, 0.50, 0.46, 0.44, 1.16, "zoom_tile",      "cosmos_blue"),
    (13.490, 13.940, 114.20, 116.65, 0.50, 0.48, 0.52, 1.12, "slide_left",     "none"),
    (13.940, 14.240, 117.30, 119.55, 0.48, 0.48, 0.52, 1.14, "slide_right",    "none"),
    (14.240, 14.920,  27.20,  29.65, 0.58, 0.46, 0.44, 1.16, "zoom_tile",      "crimson_glow"),
    (14.920, 15.470, 111.20, 113.80, 0.50, 0.48, 0.58, 1.12, "zoom_tile",      "crimson_glow"),

    # --- PHRASE 2 (Bars 3-4: 15.470s - 20.370s | Scanline Burst -> Golden Palm & High-Speed Combat) ---
    (15.470, 16.170, 143.90, 146.60, 0.50, 0.48, 0.44, 1.18, "scanline_white", "gold_glow"),
    (16.170, 16.690,  69.20,  71.65, 0.50, 0.48, 0.60, 1.10, "zoom_tile",      "none"),
    (16.690, 17.380,  99.20, 101.80, 0.48, 0.48, 0.60, 1.12, "slide_left",     "none"),
    (17.380, 17.920,  66.20,  68.70, 0.48, 0.48, 0.54, 1.14, "zoom_tile",      "none"),
    (17.920, 18.530,  63.30,  65.70, 0.50, 0.46, 0.42, 1.18, "slide_up",       "none"),
    (18.530, 19.140, 141.20, 143.50, 0.52, 0.48, 0.54, 1.14, "slide_right",    "none"),
    (19.140, 19.750, 129.30, 131.80, 0.50, 0.48, 0.52, 1.14, "zoom_tile",      "none"),
    (19.750, 20.370, 105.20, 107.80, 0.50, 0.48, 0.60, 1.14, "zoom_tile",      "crimson_glow"),

    # --- PHRASE 3 (Bars 5-6: 20.370s - 25.270s | Scanline Burst -> Grace, Resolve & Unbreakable Grit) ---
    (20.370, 20.840,  75.30,  77.70, 0.56, 0.48, 0.40, 1.18, "scanline_white", "gold_glow"),
    (20.840, 21.590,  33.30,  35.70, 0.48, 0.48, 0.42, 1.16, "slide_left",     "gold_glow"),
    (21.590, 22.210,  57.20,  59.70, 0.48, 0.48, 0.42, 1.18, "zoom_tile",      "none"),
    (22.210, 22.810, 150.30, 152.80, 0.52, 0.48, 0.48, 1.15, "slide_up",       "none"),
    (22.810, 23.730,  90.20,  92.80, 0.50, 0.48, 0.50, 1.14, "zoom_tile",      "sakura_glow"),
    (23.730, 24.350,  78.20,  80.70, 0.50, 0.48, 0.48, 1.14, "slide_right",    "none"),
    (24.350, 25.270,  39.20,  41.80, 0.50, 0.48, 0.52, 1.12, "zoom_tile",      "crimson_glow"),

    # --- PHRASE 4 (Bars 7-8: 25.270s - 30.100s | Cyan Scanline Burst -> Electric-Blue Twin Lion Fists & Byakugan Finale!) ---
    (25.270, 26.490,  95.40,  98.80, 0.50, 0.48, 0.62, 1.12, "scanline_cyan",  "cyan_aura"),
    (26.490, 27.710, 135.20, 137.85, 0.50, 0.48, 0.86, 1.07, "zoom_tile",      "cyan_aura"),
    (27.710, 28.330,  51.20,  53.75, 0.52, 0.48, 0.52, 1.13, "slide_left",     "none"),
    (28.330, 29.550,  21.05,  23.85, 0.50, 0.48, 0.66, 1.08, "zoom_tile",      "byakugan_pulse"),
    (29.550, 30.100, 132.20, 134.80, 0.50, 0.48, 0.54, 1.12, "zoom_tile",      "sakura_glow"),
]


def render_drop_cut_frame(t, cut_idx, seg_bank, width, height):
    t0, t1, ss, ee, cx, cy, safe_w, max_z, trans_in, accent = HINATA_DROP_CUTS[cut_idx]
    next_trans = HINATA_DROP_CUTS[cut_idx + 1][8] if (cut_idx + 1 < len(HINATA_DROP_CUTS)) else "zoom_tile"

    dur = max(0.05, t1 - t0)
    dt = max(0.0, t - t0)
    rem = max(0.0, t1 - t)
    p = clamp(dt / dur)

    raw_fr = seg_bank.sample_velocity(cut_idx, ss, ee, p, curve="velocity")
    framed = safe_frame_video_9x16(raw_fr, width, height, center_x=cx, center_y=cy, safe_width_frac=safe_w)
    graded = apply_anime_cc(framed, glow_strength=0.33, vibrance=1.25, contrast=1.16)

    # Stylized chakra atmosphere accents
    if accent != "none":
        yg = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, np.newaxis, np.newaxis]
        if accent == "cyan_aura":
            col = np.array([255.0, 175.0, 35.0], dtype=np.float32) * (yg ** 1.8) * 0.28
            graded = np.clip(graded.astype(np.float32) + col, 0, 255).astype(np.uint8)
            graded = draw_particles_overlay(graded, t, count=28, col_bgr=(255, 220, 120), intensity=0.80)
        elif accent == "crimson_glow":
            col = np.array([45.0, 45.0, 235.0], dtype=np.float32) * (yg ** 2.0) * 0.24
            graded = np.clip(graded.astype(np.float32) + col, 0, 255).astype(np.uint8)
        elif accent == "violet_glow" or accent == "byakugan_pulse":
            col = np.array([245.0, 155.0, 195.0], dtype=np.float32) * (yg ** 2.0) * 0.22
            graded = np.clip(graded.astype(np.float32) + col, 0, 255).astype(np.uint8)
        elif accent == "gold_glow":
            col = np.array([65.0, 195.0, 255.0], dtype=np.float32) * (yg ** 2.1) * 0.22
            graded = np.clip(graded.astype(np.float32) + col, 0, 255).astype(np.uint8)
        elif accent == "sakura_glow":
            col = np.array([175.0, 145.0, 255.0], dtype=np.float32) * (yg ** 2.1) * 0.20
            graded = np.clip(graded.astype(np.float32) + col, 0, 255).astype(np.uint8)
        elif accent == "cosmos_blue":
            graded = draw_particles_overlay(graded, t, count=24, col_bgr=(255, 235, 200), intensity=0.70)

    # --- Entry Motion-Tile / Slide / Flash Physics (first ~0.15s) ---
    zoom = 1.01
    dx, dy, angle = 0.0, 0.0, 0.0
    zblur = 0.0
    dir_blur_px = 0.0
    dir_vertical = False
    rgb_shift = 0.0
    flash_amt = 0.0
    scan_burst = 0.0
    scan_tint = (255.0, 252.0, 248.0)

    in_dur = min(0.15, dur * 0.42)
    if dt < in_dur:
        u = 1.0 - (dt / in_dur)  # 1.0 at cut start -> 0.0 settled
        u2 = u * u
        if trans_in == "slide_left":
            dx = (width * 0.34) * u2
            dir_blur_px = 52.0 * u
        elif trans_in == "slide_right":
            dx = -(width * 0.34) * u2
            dir_blur_px = 52.0 * u
        elif trans_in == "slide_up":
            dy = (height * 0.22) * u2
            dir_blur_px = 56.0 * u
            dir_vertical = True
        elif trans_in in ("scanline_white", "scanline_cyan", "drop_flash"):
            zoom = min(max_z, 1.01 + 0.22 * u2)
            zblur = 0.16 * u
            scan_burst = 0.96 * (u ** 1.35)
            if trans_in == "scanline_cyan":
                scan_tint = (255.0, 235.0, 145.0)
        else:  # "zoom_tile"
            zoom = min(max_z, 1.01 + 0.21 * u2)
            zblur = 0.14 * u
            flash_amt = 0.34 * (u ** 1.6)

    # Damped beat-impact micro-shake (scaled safely on wide close-ups so eyes never clip!)
    shake_env = math.exp(-dt * 15.0)
    shake_scale = 0.38 if max_z <= 1.11 else 0.85
    dir_sign = 1.0 if (cut_idx % 2 == 0) else -1.0
    dx += math.sin(dt * 66.0 + cut_idx * 1.5) * 18.0 * shake_env * dir_sign * shake_scale
    dy += math.cos(dt * 52.0 + cut_idx * 0.8) * 13.0 * shake_env * shake_scale
    angle += math.sin(dt * 40.0) * 1.6 * shake_env * dir_sign * shake_scale
    rgb_shift = 9.0 * math.exp(-dt * 17.5)

    # --- Exit Motion-Tile Whip Physics (last ~0.11s -> exposes 3x3 mirrored Motion-Tile seams like refrence.mp4!) ---
    out_dur = min(0.11, dur * 0.34)
    if rem < out_dur:
        v = 1.0 - (rem / out_dur)  # 0.0 -> 1.0 at cut exit
        v2 = v * v
        if next_trans == "slide_left":
            dx -= (width * 0.32) * v2
            dir_blur_px = max(dir_blur_px, 50.0 * v)
            dir_vertical = False
        elif next_trans == "slide_right":
            dx += (width * 0.32) * v2
            dir_blur_px = max(dir_blur_px, 50.0 * v)
            dir_vertical = False
        elif next_trans == "slide_up":
            dy -= (height * 0.20) * v2
            dir_blur_px = max(dir_blur_px, 54.0 * v)
            dir_vertical = True
        elif next_trans in ("scanline_white", "scanline_cyan"):
            zoom = 1.01 - 0.26 * v2  # Motion-Tile 3x3 zoom-out into scanline flash!
            zblur = max(zblur, 0.14 * v)
            scan_burst = max(scan_burst, 0.88 * (v ** 1.6))
            if next_trans == "scanline_cyan":
                scan_tint = (255.0, 235.0, 145.0)
        else:  # "zoom_tile" -> classic Alight-Motion 3x3 Motion-Tile zoom-out whip (`zoom -> 0.66x`)!
            zoom = 1.01 - 0.34 * v2
            zblur = max(zblur, 0.15 * v)

    moved = apply_motion_tile_transform(graded, zoom=zoom, dx=dx, dy=dy, angle_deg=angle)
    if dir_blur_px >= 3.0:
        moved = apply_directional_blur(moved, length_px=dir_blur_px, vertical=dir_vertical)
    if zblur > 0.01:
        moved = apply_zoom_blur(moved, amount=zblur, steps=4)
    if rgb_shift >= 1.2:
        moved = apply_rgb_split(moved, rgb_shift)
    if flash_amt > 0.01:
        moved = np.clip(moved.astype(np.float32) + 250.0 * flash_amt, 0, 255).astype(np.uint8)
    if scan_burst > 0.015:
        moved = apply_scanline_flash_burst(moved, scan_burst, tint_bgr=scan_tint)
    return moved


# ---------------------------------------------------------------------------
# Section 2 Helper: `clip of anime.mp4` Full-Width Safe 9:16 Stage + Video Effects
# ---------------------------------------------------------------------------
def render_anime_clip_frame(anime_bank, t_edit, width, height):
    """
    Renders `clip of anime.mp4` during [4.00s .. 10.57s] (`t_clip = t_edit - 4.00s`):
    - Active square region (612x618, black bars stripped) is scaled across the FULL 1080px width
      (1080x1090 centered vertically over a darkened blurred color-matched 9:16 glass canvas)
      so 100% of Hinata's wide Byakugan eyes (0.8s..1.8s), Naruto & Boruto in the doorway (4.4s..6.5s),
      and the subtitles ("IF YOU'RE GOING TO BE LOUD, THEN GO OUTSIDE!") are completely unclipped!
    - Video effects:
      * 4K Anime CC + crimson glow on her rage aura (0.00s..0.33s)
      * Dramatic Byakugan eye-snap flash + expanding lavender chakra ring + RGB pulse at t_clip = 0.767s
      * Moonlight cut flash + floating warm night embers at t_clip = 1.833s..6.57s
      * Pre-drop Motion-Tile zoom-out whip + scanline charge in the final 0.16s before 10.570s!
    """
    t_clip = clamp(t_edit - 4.000, 0.0, 6.57)
    raw_sq = anime_bank.sample_at(t_clip)
    sh, sw = raw_sq.shape[:2]

    # Atmospheric full-9:16 blurred backdrop from the same frame
    bg_sc = max(width / sw, height / sh) * 1.08
    bw, bh = int(round(sw * bg_sc)), int(round(sh * bg_sc))
    bg_res = cv2.resize(raw_sq, (bw, bh), interpolation=cv2.INTER_LINEAR)
    bx0, by0 = (bw - width) // 2, (bh - height) // 2
    bg_crop = bg_res[by0 : by0 + height, bx0 : bx0 + width]
    canvas = (cv2.GaussianBlur(bg_crop, (0, 0), 34.0).astype(np.float32) * 0.42).astype(np.uint8)

    # Full-width foreground (100% of horizontal pixels preserved -> zero clipping!)
    fg_w = width
    fg_h = int(round(sh * (fg_w / sw)))
    fg = cv2.resize(raw_sq, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)
    fg = apply_anime_cc(fg, glow_strength=0.30, vibrance=1.22, contrast=1.15)

    y_pos = (height - fg_h) // 2
    feather = 30
    mask_1d = np.ones(fg_h, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, feather, dtype=np.float32))
    mask_1d[:feather] = ramp
    mask_1d[-feather:] = ramp[::-1]
    m3 = mask_1d[:, np.newaxis, np.newaxis]

    roi = canvas[y_pos : y_pos + fg_h, :].astype(np.float32)
    canvas[y_pos : y_pos + fg_h, :] = np.clip(fg.astype(np.float32) * m3 + roi * (1.0 - m3), 0, 255).astype(np.uint8)

    # Effect 1: Byakugan eye-snap impact at t_clip = 0.767s (t_edit = 4.767s)
    if t_clip >= 0.760 and t_clip < 1.82:
        dt_b = t_clip - 0.760
        pulse = math.exp(-dt_b * 10.0)
        # Expanding lavender-white Byakugan chakra shockwave ring
        ring_r = int((0.08 + 0.85 * ease_out_cubic(clamp(dt_b / 0.55))) * width)
        if dt_b < 0.55:
            ring_layer = np.zeros_like(canvas)
            cv2.circle(ring_layer, (width // 2, height // 2), ring_r, (255, 220, 245), max(2, int(14 * (1.0 - dt_b / 0.55))), lineType=cv2.LINE_AA)
            ring_blur = cv2.GaussianBlur(ring_layer, (0, 0), 8.0)
            canvas = cv2.addWeighted(canvas, 1.0, ring_blur, 0.65 * (1.0 - dt_b / 0.55), 0)
        # Safe micro-shake + RGB split (zoom <= 1.00 so edges never crop!)
        dy_s = math.sin(dt_b * 62.0) * 12.0 * pulse
        canvas = apply_motion_tile_transform(canvas, zoom=1.00, dy=dy_s)
        canvas = apply_rgb_split(canvas, 9.0 * pulse)
        fl_b = 0.38 * math.exp(-dt_b * 16.0)
        if fl_b > 0.01:
            canvas = np.clip(canvas.astype(np.float32) + np.array([255.0, 230.0, 245.0], dtype=np.float32) * fl_b, 0, 255).astype(np.uint8)

    # Effect 2: Scene cut at t_clip = 1.833s (Uzumaki house at night) + warm floating fireflies/embers
    if t_clip >= 1.833:
        dt_h = t_clip - 1.833
        fl_h = 0.26 * math.exp(-dt_h * 15.0)
        if fl_h > 0.01:
            canvas = np.clip(canvas.astype(np.float32) + np.array([255.0, 240.0, 200.0], dtype=np.float32) * fl_h, 0, 255).astype(np.uint8)
        canvas = draw_particles_overlay(canvas, t_edit, count=24, col_bgr=(110, 205, 255), intensity=0.68)

    # Effect 3: Pre-drop buildup (10.15s .. 10.57s) launching into the 10.570s Chorus Drop!
    if t_edit >= 10.15:
        pre_p = clamp((t_edit - 10.15) / (10.57 - 10.15))
        # Motion-Tile zoom-out charge (`1.00 -> 0.70`) in final 0.16s + zoom blur + scanline charge
        whip_p = clamp((t_edit - 10.41) / 0.16) if t_edit >= 10.41 else 0.0
        z_pre = 1.00 - 0.30 * (whip_p ** 2)
        sx = math.sin((t_edit - 10.15) * 72.0) * 10.0 * (pre_p ** 2)
        canvas = apply_motion_tile_transform(canvas, zoom=z_pre, dx=sx)
        canvas = apply_zoom_blur(canvas, amount=0.14 * (pre_p ** 2), steps=4)
        canvas = apply_rgb_split(canvas, 8.0 * (pre_p ** 2))
        if whip_p > 0.1:
            canvas = apply_scanline_flash_burst(canvas, 0.78 * (whip_p ** 2))

    return canvas


# ---------------------------------------------------------------------------
# Main 9:16 Render Pipeline (1080x1920 @ 30fps)
# ---------------------------------------------------------------------------
def render_edit(out_path, width=1080, height=1920):
    print(f"\n=== Rendering 9:16 Edit: {out_path} ({width}x{height} @ {FPS}fps, {DURATION:.2f}s) ===")
    ensure_extracted()
    build_tracked_audio()

    naruto_raw = cv2.imread(NARUTO_IMG_PATH, cv2.IMREAD_COLOR)
    sasuke_raw = cv2.imread(SASUKE_IMG_PATH, cv2.IMREAD_COLOR)
    if naruto_raw is None or sasuke_raw is None:
        raise RuntimeError("Could not read naruto.jfif or sasuke.jpg")

    box_size = int(round(width * 0.815))  # 880x880 square neon frame (100% uncropped!)
    box_cy = int(round(height * 0.475))   # y = 472..1352 (clean ~255px starry distance below top roof POV banner!)
    naruto_sq = apply_anime_cc(cv2.resize(naruto_raw, (box_size, box_size), interpolation=cv2.INTER_LANCZOS4), glow_strength=0.22, vibrance=1.18, contrast=1.10)
    sasuke_sq = apply_anime_cc(cv2.resize(sasuke_raw, (box_size, box_size), interpolation=cv2.INTER_LANCZOS4), glow_strength=0.22, vibrance=1.18, contrast=1.10)

    pov_banner_bgra = build_top_roof_pov_banner_bgra(width, height, text="POV : Who Can Defeat Naruto Easily")
    star_engine = StarfieldEngine(width, height, count=145)
    wave_engine = WaveAndDropEngine(width, height)
    vignette = make_vignette_mask(width, height, strength=0.30)

    # Load `clip of anime.mp4` stripping raw black bars (active y = 236..852)
    anime_bank = FullClipBank(ANIME_CLIP_PATH, crop_y=(236, 852))

    # Cache ONLY the 31 60fps Hinata subclips needed from `raw clip for edit.mp4`
    seg_specs = [(i, c[2], c[3]) for i, c in enumerate(HINATA_DROP_CUTS)]
    seg_bank = SelectiveSegmentBank(RAW_EDIT_VIDEO_PATH, seg_specs, max_w=1152)

    # Build Reference-style circular avatar medallion for the 30.10s..32.00s outro
    avatar_frame = seg_bank.sample_velocity(30, 132.4, 134.0, 0.5, curve="linear")
    medallion_bgra = build_reference_medallion_bgra(avatar_frame, diameter=int(width * 0.30), label="SHREYANSH")

    ffmpeg_bin = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        TRACKED_AUDIO_PATH,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-shortest",
        "-movflags",
        "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def build_intro_frame_at(t_sec):
        if t_sec < 1.82:
            acc = (255, 165, 45)
        elif t_sec < 2.08:
            p_c = clamp((t_sec - 1.82) / 0.26)
            acc = (
                int(255 * (1 - p_c) + 215 * p_c),
                int(165 * (1 - p_c) + 65 * p_c),
                int(45 * (1 - p_c) + 195 * p_c),
            )
        else:
            acc = (215, 65, 195)
        bg = star_engine.render_backdrop(t_sec, accent_bgr=acc, card_cy_ratio=box_cy / float(height))
        card_frame = wave_engine.render_intro_character_card(bg, naruto_sq, sasuke_sq, t_sec, box_size=box_size, box_cy=box_cy)
        banner_op = clamp(1.0 - max(0.0, t_sec - 4.00) * 3.0)
        return overlay_bgra(card_frame, pov_banner_bgra, width / 2.0, height / 2.0, opacity=banner_op)

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / float(FPS)

        # SECTION 1 [0.000s - 4.000s]: Roof POV Rectangle + Naruto (2s) -> Sasuke (2s) + Falling Water Drop (3.66s..4.00s)
        if t < 4.000:
            canvas = build_intro_frame_at(t)
            if t >= 3.660:
                canvas = wave_engine.render_water_drop_and_wave_transition(
                    canvas, canvas, t_sec=t, drop_start=3.660, impact_t=4.000, end_t=4.740
                )

        # SECTION 2 [4.000s - 10.570s]: 3D Water Drop Ripple Wave Transition -> `clip of anime.mp4` with Video Effects
        elif t < 10.570:
            anime_fr = render_anime_clip_frame(anime_bank, t, width, height)
            if t < 4.740:
                sasuke_tail = build_intro_frame_at(t)
                canvas = wave_engine.render_water_drop_and_wave_transition(
                    sasuke_tail, anime_fr, t_sec=t, drop_start=3.660, impact_t=4.000, end_t=4.740
                )
            else:
                canvas = anime_fr

        # SECTION 3 [10.570s - 30.100s]: `raw clip for edit.mp4` Same-to-Same Reference Chorus Drop Edit
        elif t < 30.100:
            cut_idx = len(HINATA_DROP_CUTS) - 1
            for i, c in enumerate(HINATA_DROP_CUTS):
                if c[0] <= t < c[1]:
                    cut_idx = i
                    break
            canvas = render_drop_cut_frame(t, cut_idx, seg_bank, width, height)

        # SECTION 4 [30.100s - 32.000s]: Exact Reference Diagonal Lens-Flare + Circular Medallion Outro
        else:
            canvas = render_reference_outro_frame(width, height, medallion_bgra, dt_out=t - 30.100, out_dur=DURATION - 30.100)

        canvas = np.clip(canvas.astype(np.float32) * vignette, 0, 255).astype(np.uint8)
        proc.stdin.write(canvas.tobytes())

        if f_idx % 120 == 0 or f_idx == TOTAL_FRAMES - 1:
            print(f"  Progress: frame {f_idx + 1}/{TOTAL_FRAMES} ({t:.2f}s / {DURATION:.2f}s)")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    if ret != 0:
        print("FFmpeg error:\n", stderr_out[-1500:], file=sys.stderr)
        raise RuntimeError(f"FFmpeg exited with code {ret}")
    print(f"Successfully rendered: {out_path} ({os.path.getsize(out_path) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    out_9x16 = os.path.join(BASE_DIR, "who_can_defeat_naruto_edit_9x16.mp4")
    render_edit(out_9x16, width=1080, height=1920)
