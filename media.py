"""Image and video preprocessing for Muse Glimmer 1.5: decode, resize, patchify, frame sampling, timestamps, prompt
layout, and the 1.5 video pool.

Restates transformers' MuseGlimmerImageProcessor / MuseGlimmerVideoProcessor / MuseGlimmerProcessor (torchvision
backend, Apache-2.0) for processor_config.json, plus the Glimmer 1.5 video deltas from the draft reference ports
(vLLM PR #75696, SGLang PR #59492, llama.cpp PR #35153): video frames are resized to cells of
patch × merge × pool = 56 px (≤ 256 cells per frame pair), and the ViT output of each frame pair gets a contiguous
2×2 average pool on its raster grid before the pixel shuffle, so a pair costs (cells) tokens, ≤ 256.
tests/test_level0_media.py checks equality against the pinned processor and the reference functions.

Frame indices use float64 linspace truncation, as all three 1.5 references do (llama.cpp's comment: "MuseGlimmer uses
float64 linspace truncation"); transformers' 1.0 sample_frames uses float32 and can pick a different frame on long
clips (the test reports where).
"""
import io
import itertools
import json
import math
import subprocess

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.v2 import functional as tvF

from chat.tok import VID_END, VID_SEP, VID_START, VIDEO

Image.MAX_IMAGE_PIXELS = 1 << 30  # big photos are expected; smart_resize caps the work

PATCH, MERGE, TEMPORAL = 14, 2, 2
MAX_IMAGE_TOKENS = 4096
VIDEO_FPS, VIDEO_MAX_FRAMES, VIDEO_MAX_CELLS, VIDEO_POOL = 2.0, 600, 256, 2  # video_compression_ratio 4 = 2×2
RESCALE = 0.00392156862745098
MEAN = STD = (0.5, 0.5, 0.5)
STAMP = 'Time: {:.1f}s'


def smart_resize(height, width, cell, max_cells):
    """transformers' smart_resize: the integer cell grid closest to the input aspect ratio under the cap -> pixels."""
    ih, iw = height / cell, width / cell
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_cells:
        ih = (max_cells / ratio) ** 0.5
        iw = ih * ratio
    cands = [(a, b) for a, b in set(itertools.product((math.floor(ih), math.ceil(ih)), (math.floor(iw), math.ceil(iw))))
             if a >= 1 and b >= 1 and a * b <= max_cells]
    if not cands:
        cands = [(max(1, round(ih)), max(1, round(iw)))]
    a, b = min(cands, key=lambda g: abs(g[0] / g[1] - height / width))
    return a * cell, b * cell


# ------------------------------------------------------------------------------------------------------------ images

def decode_image(raw):
    """bytes -> uint8 [3, H, W]: EXIF upright, alpha composited on white (transformers' convert_to_rgb)."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
    return to_rgb_tensor(im)


def to_rgb_tensor(im):
    if 'A' in im.getbands() or im.info.get('transparency') is not None:
        im = Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im.convert('RGBA'))
    return torch.from_numpy(np.array(im.convert('RGB'))).permute(2, 0, 1).contiguous()


def image_size(raw):
    """(H, W) upright, from the header alone."""
    im = Image.open(io.BytesIO(raw))
    w, h = im.size
    return (w, h) if im.getexif().get(0x0112, 1) in (5, 6, 7, 8) else (h, w)


def image_grid(height, width):
    """(1, gh, gw) ViT patches; LM tokens = gh * gw / 4."""
    h, w = smart_resize(height, width, PATCH * MERGE, MAX_IMAGE_TOKENS)
    return 1, h // PATCH, w // PATCH


def _resize(x, h, w):
    # LANCZOS on uint8, as transformers' torchvision backend (needs torchvision >= 0.27 on CPU; PIL differs by <= 2)
    return tvF.resize(x, [h, w], interpolation=tvF.InterpolationMode.LANCZOS, antialias=True)


def _normalize(x):
    mean = torch.tensor(MEAN) * (1.0 / RESCALE)  # fused rescale + normalize, as transformers
    std = torch.tensor(STD) * (1.0 / RESCALE)
    return tvF.normalize(x.to(torch.float32), mean.tolist(), std.tolist(), inplace=True)


def preprocess_image(x):
    """uint8 [3, H, W] -> pixel_values [gh * gw, 2 * 3 * 14 * 14] float32 (patch = (temporal, channel, py, px), the
    still frame in both temporal slots), grid (1, gh, gw)."""
    _, gh, gw = image_grid(x.shape[1], x.shape[2])
    x = _normalize(_resize(x[None], gh * PATCH, gw * PATCH))
    p = x.view(1, 3, gh, PATCH, gw, PATCH).permute(0, 2, 4, 1, 3, 5)
    p = p.unsqueeze(3).expand(-1, -1, -1, TEMPORAL, -1, -1, -1).reshape(gh * gw, TEMPORAL * 3 * PATCH * PATCH)
    return p, (1, gh, gw)


def image_prompt_ids(grid):
    from chat.tok import IMAGE_END, IMAGE_START, PATCH as PATCH_ID
    return [IMAGE_START] + [PATCH_ID] * (grid[1] * grid[2] // MERGE ** 2) + [IMAGE_END]


# ------------------------------------------------------------------------------------------------------------ videos

def sample_indices(total_frames, src_fps, fps=VIDEO_FPS, max_frames=VIDEO_MAX_FRAMES):
    """Uniform frame indices: ~fps frames per second, at most max_frames, an even count (>= 2 unless the clip has
    one frame; then it is padded by repeating it)."""
    n = min(int(total_frames * fps / src_fps), max_frames, total_frames)
    n = max(TEMPORAL, n // TEMPORAL * TEMPORAL)
    n = min(n, total_frames)
    return torch.linspace(0, total_frames - 1, n, dtype=torch.float64).long().tolist()


def video_layout(width, height, total_frames, src_fps):
    """Everything the prompt needs, from container metadata only (no decode): sampled indices, per-pair timestamps,
    ViT grid (pairs, gh, gw) and LM tokens per pair."""
    idx = sample_indices(total_frames, src_fps)
    idx = idx + [idx[-1]] * (-len(idx) % TEMPORAL)
    rh, rw = smart_resize(height, width, PATCH * MERGE * VIDEO_POOL, VIDEO_MAX_CELLS)
    pairs = len(idx) // TEMPORAL
    return dict(indices=idx, timestamps=[idx[g * TEMPORAL] / src_fps for g in range(pairs)], size=(rh, rw),
                grid=(pairs, rh // PATCH, rw // PATCH), tokens_per_pair=(rh // PATCH) * (rw // PATCH) // (MERGE * VIDEO_POOL) ** 2)


def video_prompt_ids(layout, tok):
    """<|vid_start|> Time: 0.0s <|video|>×n <|vid_frame_separator|> Time: 1.0s ... <|vid_end|>."""
    out = [VID_START]
    ts = layout['timestamps']
    for g, t in enumerate(ts):
        out += tok.encode(STAMP.format(t)) + [VIDEO] * layout['tokens_per_pair']
        out.append(VID_SEP if g < len(ts) - 1 else VID_END)
    return out


def preprocess_video(frames, size):
    """uint8 [T, 3, H, W] sampled frames (T even; one chunk of a video is fine) -> pixel_values
    [T/2 * gh * gw, 2 * 3 * 14 * 14] float32 in (pair, row, col) raster order, grid (T/2, gh, gw)."""
    if frames.shape[0] % TEMPORAL:
        frames = torch.cat([frames, frames[-1:].expand(TEMPORAL - frames.shape[0] % TEMPORAL, -1, -1, -1)])
    rh, rw = size
    x = _normalize(_resize(frames, rh, rw))
    t, gh, gw = x.shape[0] // TEMPORAL, rh // PATCH, rw // PATCH
    p = x.view(t, TEMPORAL, 3, gh, PATCH, gw, PATCH).permute(0, 3, 5, 1, 2, 4, 6)
    return p.reshape(t * gh * gw, TEMPORAL * 3 * PATCH * PATCH), (t, gh, gw)


def pool_video_features(x, grid, pool=VIDEO_POOL):
    """ViT output [t * gh * gw, D] (raster order per pair) -> [t * gh/pool * gw/pool, D]: contiguous pool × pool mean,
    in fp32, cast back; runs before the pixel shuffle."""
    t, gh, gw = grid
    d = x.shape[-1]
    y = x.view(t, gh // pool, pool, gw // pool, pool, d).float().mean(dim=(2, 4))
    return y.to(x.dtype).reshape(-1, d)


# ------------------------------------------------------------------------------------------------------------ ffmpeg

def probe(path):
    """{'width', 'height', 'frames', 'fps', 'duration'} of the first video stream (packets counted, not trusted)."""
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                          'stream=width,height,avg_frame_rate,nb_read_packets,duration', '-of', 'json', path],
                         check=True, capture_output=True, text=True).stdout
    s = json.loads(out)['streams'][0]
    num, den = (int(v) for v in s['avg_frame_rate'].split('/'))
    return dict(width=int(s['width']), height=int(s['height']), frames=int(s['nb_read_packets']), fps=num / den,
                duration=float(s.get('duration') or 0))


def decode_frames(path, indices, width, height):
    """The frames at `indices` (sorted, repeats allowed) as uint8 [n, 3, H, W], streamed from ffmpeg rgb24."""
    want = {}
    for i in indices:
        want[i] = want.get(i, 0) + 1
    n = width * height * 3
    proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:v:0', '-vsync', 'passthrough', '-f',
                             'rawvideo', '-pix_fmt', 'rgb24', 'pipe:'], stdout=subprocess.PIPE)
    out, i, last = [], 0, max(indices)
    try:
        while i <= last:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                raise ValueError(f'{path}: stream ended at frame {i}, wanted {last}')
            if i in want:
                f = torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(height, width, 3).permute(2, 0, 1)
                out += [f] * want[i]
            i += 1
    finally:
        proc.kill()
        proc.wait()
    return torch.stack(out)
