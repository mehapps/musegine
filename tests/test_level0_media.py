"""Level 0: media.py == transformers' MuseGlimmer image/video processors bit for bit, plus the Glimmer 1.5 video deltas
(56-px cells, 2×2 pool) against the draft reference ports, on 3 synthetic ffmpeg clips (short, odd frame count / NTSC
rate / odd size, > 300 s). Frame decode itself (ffmpeg rgb24) is shared by both sides, not compared.

`_vllm_sample_video_indices`, `_vllm_pool`, `_sglang_sample` and `_sglang_pool` are copied from vLLM PR #75696 and SGLang
PR #59492 (both Apache-2.0, the vLLM and SGLang authors) as reference implementations."""
import io
import math
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image

import media as M
from chat.tok import Tok

MODELS = os.environ.get('MG_MODELS', os.path.expanduser('~/llm/models'))
TARGET = os.path.join(MODELS, 'Muse-Glimmer-1.5-30B-NVFP4')
pytestmark = [pytest.mark.skipif(not os.path.isdir(TARGET), reason='checkpoint not downloaded'),
              pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs ffmpeg')]


# ------------------------------------------------------------------ reference functions (copied, see module docstring)

def _vllm_sample_video_indices(total_frames, avg_fps, sampling_fps, max_frames, temporal_patch_size):
    n = int(total_frames * sampling_fps / avg_fps)
    n = min(max(temporal_patch_size, n), max_frames, total_frames)
    n = max(temporal_patch_size, (n // temporal_patch_size) * temporal_patch_size)
    return torch.linspace(0, total_frames - 1, n, dtype=torch.float64).long().tolist()


def _sglang_sample(total_frames, avg_fps, sampling_fps=2.0, max_frames=600, pt=2):
    src_fps = float(avg_fps) if avg_fps and avg_fps > 0 else 24.0
    n = int(total_frames * sampling_fps / src_fps)
    n = min(max(pt, n), max_frames, total_frames)
    n = max(pt, (n // pt) * pt)
    indices = torch.linspace(0, total_frames - 1, n, dtype=torch.float64).long().tolist()
    timestamps = [float(i) / src_fps for i in indices]
    return indices, timestamps


def _vllm_pool(hidden_states, grids, pool_factor):
    dim = hidden_states.shape[-1]
    pooled_chunks, offset = [], 0
    for grid_height, grid_width in grids:
        n = grid_height * grid_width
        ph, pw = grid_height // pool_factor, grid_width // pool_factor
        chunk = (hidden_states[offset: offset + n].view(ph, pool_factor, pw, pool_factor, dim).float()
                 .mean(dim=(1, 3)).to(hidden_states.dtype).reshape(-1, dim))
        pooled_chunks.append(chunk)
        offset += n
    return torch.cat(pooled_chunks, dim=0)


def _sglang_pool(hidden_states, grid_thw, pool_factor):
    dim = hidden_states.shape[-1]
    pooled_chunks, offset = [], 0
    for frames, height, width in grid_thw.tolist():
        n = frames * height * width
        chunk = hidden_states[offset: offset + n]
        chunk = (chunk.view(frames, height // pool_factor, pool_factor, width // pool_factor, pool_factor, dim)
                 .float().mean(dim=(2, 4)).to(hidden_states.dtype).reshape(-1, dim))
        pooled_chunks.append(chunk)
        offset += n
    return torch.cat(pooled_chunks, dim=0)


# ------------------------------------------------------------------ fixtures

@pytest.fixture(scope='module')
def tok():
    return Tok(TARGET)


@pytest.fixture(scope='module')
def hf():
    from transformers import MuseGlimmerProcessor
    p = MuseGlimmerProcessor.from_pretrained(TARGET)
    p.video_processor.merge_size = 4  # 1.5: merge 2 × pool 2 = 56-px cells; also tokens per pair = h·w / 16
    return p


CLIPS = {  # name: (lavfi size, rate, frames)
    'short': ('1280x720', '30', 352),          # 11.7 s; HF's float32 linspace picks one different frame here
    'odd': ('333x197', '30000/1001', 105),     # odd size, NTSC rate, 7 frames at 2 fps -> 6
    'long': ('640x360', '24', 7440),           # 310 s -> capped at 600 frames
}


@pytest.fixture(scope='module')
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp('clips')
    out = {}
    for name, (size, rate, n) in CLIPS.items():
        p = str(d / f'{name}.mp4')
        w, h = (int(v) for v in size.split('x'))  # testsrc2 rounds odd sizes down to even, so crop
        src = f'testsrc2=size={w + w % 2}x{h + h % 2}:rate={rate},format=yuv444p,crop={w}:{h}:0:0'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', src, '-frames:v', str(n), '-threads', '2', '-c:v', 'libx264', '-preset', 'ultrafast',
                        '-pix_fmt', 'yuv444p', p], check=True)
        out[name] = p
    return out


# ------------------------------------------------------------------ resize / images

def test_smart_resize_matches_hf():
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import smart_resize as hf_img
    from transformers.models.muse_glimmer.video_processing_muse_glimmer import smart_resize as hf_vid
    rng = np.random.default_rng(0)
    sizes = [(1, 1), (1, 5000), (5000, 1), (28, 28), (1792, 1792), (1793, 1792), (1080, 1920), (4000, 3000),
             (197, 333)] + [tuple(int(v) for v in rng.integers(1, 6000, 2)) for _ in range(2000)]
    for h, w in sizes:
        assert M.smart_resize(h, w, 28, 4096) == hf_img(h, w, 28, 4096)
        assert M.smart_resize(h, w, 56, 256) == hf_vid(h, w, 56, 256)


def _png(arr, mode=None):
    b = io.BytesIO()
    Image.fromarray(arr, mode).save(b, 'PNG')
    return b.getvalue()


def _images():
    rng = np.random.default_rng(1)
    yield 'rgb_small', _png(rng.integers(0, 256, (37, 53, 3), dtype=np.uint8))
    yield 'rgb_wide', _png(rng.integers(0, 256, (300, 1999, 3), dtype=np.uint8))
    yield 'rgb_max', _png(rng.integers(0, 256, (2000, 3000, 3), dtype=np.uint8))
    yield 'tiny', _png(rng.integers(0, 256, (1, 1, 3), dtype=np.uint8))
    yield 'rgba', _png(rng.integers(0, 256, (120, 90, 4), dtype=np.uint8))
    yield 'gray', _png(rng.integers(0, 256, (64, 200), dtype=np.uint8))
    p = Image.fromarray(rng.integers(0, 256, (50, 70), dtype=np.uint8), 'L').convert('P')
    p.info['transparency'] = 3
    b = io.BytesIO()
    p.save(b, 'PNG', transparency=3)
    yield 'palette_transparency', b.getvalue()
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)).save(b, 'JPEG', quality=90)
    yield 'jpeg', b.getvalue()


@pytest.mark.parametrize('name,raw', list(_images()), ids=[n for n, _ in _images()])
def test_image_parity(hf, tok, name, raw):
    im = Image.open(io.BytesIO(raw))
    want = hf.image_processor(images=[im], return_tensors='pt')
    x = M.decode_image(raw)
    pv, grid = M.preprocess_image(x)
    assert tuple(want['image_grid_thw'][0].tolist()) == grid == M.image_grid(*M.image_size(raw))
    assert pv.dtype == want['pixel_values'].dtype and torch.equal(pv, want['pixel_values'])
    text = hf(text='<|patch|>', images=[im], add_special_tokens=False, return_tensors='pt')['input_ids'][0].tolist()
    assert text == M.image_prompt_ids(grid)
    assert grid[1] * grid[2] // 4 <= 4096


# ------------------------------------------------------------------ videos

def test_pool_matches_references():
    torch.manual_seed(0)
    grid = (3, 8, 12)
    x = torch.randn(3 * 8 * 12, 16).to(torch.bfloat16)
    ours = M.pool_video_features(x, grid)
    assert torch.equal(ours, _vllm_pool(x, [(8, 12)] * 3, 2))
    assert torch.equal(ours, _sglang_pool(x, torch.tensor([grid]), 2))
    # contiguous raster blocks: output (t, r, c) is the mean of rows 2r..2r+1, cols 2c..2c+1 of pair t
    v = x.view(3, 8, 12, 16).float()
    assert torch.equal(ours.view(3, 4, 6, 16)[1, 2, 3], v[1, 4:6, 6:8].mean(dim=(0, 1)).to(torch.bfloat16))


@pytest.mark.parametrize('name', list(CLIPS))
def test_video_clip_parity(hf, tok, clips, name, capsys):
    path = clips[name]
    info = M.probe(path)
    assert info['frames'] == CLIPS[name][2] and f"{info['width']}x{info['height']}" == CLIPS[name][0]
    lay = M.video_layout(info['width'], info['height'], info['frames'], info['fps'])
    idx = lay['indices']
    assert len(idx) % 2 == 0 and len(idx) <= 600
    # frame indices / timestamps == the 1.5 reference ports
    assert idx == _vllm_sample_video_indices(info['frames'], info['fps'], 2.0, 600, 2)
    s_idx, s_ts = _sglang_sample(info['frames'], info['fps'])
    assert idx == s_idx and lay['timestamps'] == s_ts[::2]
    # ... and to transformers' 1.0 sample_frames up to its float32 linspace
    from transformers.video_utils import VideoMetadata
    meta = VideoMetadata(total_num_frames=info['frames'], fps=info['fps'])
    hf_idx = hf.video_processor.sample_frames(meta, temporal_patch_size=2, num_frames=600, fps=2.0).tolist()
    assert len(hf_idx) == len(idx)
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(idx, hf_idx)) if a != b]
    assert all(abs(a - b) == 1 for _, a, b in diff)
    with capsys.disabled():
        print(f'\n[{name}] {info}  sampled {len(idx)} frames, grid {lay["grid"]}, {lay["tokens_per_pair"]} tok/pair, '
              f'HF float32 index diffs (pos, ours, hf): {diff}')
    # pixels: ours == HF's video processor (1.5 cell size) on the same decoded frames, compared in chunks of pairs
    frames = M.decode_frames(path, idx, info['width'], info['height'])
    assert frames.shape[0] == len(idx)
    step = 100
    rows = 0
    for c in range(0, len(idx), step):
        f = frames[c:c + step]
        pv, grid = M.preprocess_video(f, lay['size'])
        want = hf.video_processor(videos=[f], do_sample_frames=False, max_video_frame_tokens=256, return_tensors='pt')
        assert tuple(want['video_grid_thw'][0].tolist()) == grid == (f.shape[0] // 2,) + lay['grid'][1:]
        assert torch.equal(pv, want['pixel_values_videos'])
        rows += pv.shape[0]
    assert rows == math.prod(lay['grid'])
    # prompt layout: ours == HF processor's replace_video_token (merge 4) on the same metadata, tokenized by HF
    meta.frames_indices = idx
    s = hf.replace_video_token({'video_grid_thw': torch.tensor([lay['grid']]), 'video_metadata': [meta]}, 0)
    ids = M.video_prompt_ids(lay, tok)
    assert ids == hf.tokenizer.encode(s, add_special_tokens=False)
    assert ids.count(200091) == lay['grid'][0] * lay['tokens_per_pair']


def test_odd_and_tiny_frame_counts():
    for total, fps in [(1, 30), (2, 30), (3, 30), (15, 30), (16, 30), (17, 30), (601, 2), (1201, 2), (59, 29.97)]:
        lay = M.video_layout(640, 480, total, fps)
        assert lay['indices'][:len(_vllm_sample_video_indices(total, fps, 2.0, 600, 2))] == \
            _vllm_sample_video_indices(total, fps, 2.0, 600, 2)
        assert len(lay['indices']) % 2 == 0 and lay['grid'][0] == len(lay['indices']) // 2
    assert M.video_layout(640, 480, 1, 30)['indices'] == [0, 0]  # one frame, padded by repeating it


def test_token_counts(hf, tok, capsys):
    """ARCHITECTURE §2 video claims: 256 tokens per frame pair (128 per frame) at the cap, ~79k for a 5-min clip.
    Layouts from metadata only, each checked against HF's replace_video_token (merge 4)."""
    from transformers.video_utils import VideoMetadata
    rows = []
    for w, h, secs, fps in [(896, 896, 300, 30), (1920, 1080, 300, 30), (1280, 720, 300, 24), (640, 360, 300, 24),
                            (896, 896, 30, 30), (1920, 1080, 600, 30), (320, 240, 60, 30)]:
        lay = M.video_layout(w, h, secs * fps, fps)
        ids = M.video_prompt_ids(lay, tok)
        meta = VideoMetadata(total_num_frames=secs * fps, fps=fps, frames_indices=lay['indices'])
        s = hf.replace_video_token({'video_grid_thw': torch.tensor([lay['grid']]), 'video_metadata': [meta]}, 0)
        assert ids == hf.tokenizer.encode(s, add_special_tokens=False)
        n = len(ids)
        rows.append((w, h, secs, lay['grid'], lay['tokens_per_pair'], n))
    with capsys.disabled():
        for r in rows:
            print(f'\n{r[0]}x{r[1]} {r[2]} s: grid {r[3]}, {r[4]} tok/pair, prompt {r[5]} tokens', end='')
        print()
    sq5 = rows[0]
    assert sq5[3] == (300, 64, 64) and sq5[4] == 256  # 4,096 ViT patches -> pool 32×32 -> shuffle 16×16
    assert 78_500 <= sq5[5] <= 79_500
    assert rows[1][4] == 252 and rows[2][4] == 252  # 16:9 at ≥ 720p: 12 × 21 cells
    assert 7_700 <= rows[4][5] <= 8_000  # 30 s square ≈ 7.9k
    assert rows[5][3][0] == 300  # 10 min still 600 frames
