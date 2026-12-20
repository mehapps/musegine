"""A tiny synthetic Muse Glimmer checkpoint for the CPU engine tests: the real layout and formats (NVFP4 text weights
with per-tensor ws2, MXFP8 + NVFP4 ViT, BF16 norms / adapter, an edit file), the kvpool-fixed parts kept (52 layers
3:1 sliding/global, 2 KV heads x 128, window 2048, vocab 202048, the real tokenizer), everything else small
(hidden 256, 4 Q heads, FFN 512, ViT width 192 x 4 layers). Random weights, quantized with the kref quantizers."""
import json
import os

import torch
from safetensors.torch import save_file

from tests import kref

REAL = os.environ.get('MG_MODEL', os.path.expanduser('~/llm/models/Muse-Glimmer-1.5-30B-NVFP4'))
H, NH, FFN, VW, VH, VFFN, VL, AD = 256, 4, 512, 192, 2, 256, 4, 256
V, L, HD, NKV = 202048, 52, 128, 2


def _nvfp4(out, name, w):
    ws2 = float(w.abs().amax()) / (448 * 6)
    codes, sc = kref.nvfp4_quant(w, 1.0 / ws2)
    out[name + '.weight'], out[name + '.weight_scale'] = codes, sc
    out[name + '.weight_scale_2'] = torch.tensor([ws2], dtype=torch.float32)


def _mxfp8(out, name, w):
    amax = w.view(w.shape[0], -1, 32).abs().amax(-1).clamp(min=2.0 ** -100)
    e = torch.floor(torch.log2(amax)) - 8
    out[name + '.weight'] = (w.view(w.shape[0], -1, 32) / torch.exp2(e)[..., None]).clamp(-448, 448).to(kref.F8) \
        .view(w.shape)
    out[name + '.weight_scale_inv'] = (e + 127).to(torch.uint8)


def make(d, seed=0):
    """Write the tiny checkpoint (+ edit file `edit.safetensors`) into directory d; -> (model_dir, edit_path)."""
    os.makedirs(d, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s, std=1.0: torch.randn(*s, generator=g) * std  # noqa: E731
    with open(os.path.join(REAL, 'config.json')) as f:
        c = json.load(f)
    t, v = c['text_config'], c['vision_config']
    t.update(hidden_size=H, num_attention_heads=NH, intermediate_size=FFN)
    v.update(hidden_size=VW, num_attention_heads=VH, intermediate_size=VFFN, num_hidden_layers=VL,
             layer_types=['window_attention'] * (VL - 1) + ['full_attention'])
    c.pop('quantization_config', None)
    with open(os.path.join(d, 'config.json'), 'w') as f:
        json.dump(c, f)
    for fn in ('tokenizer.json', 'tokenizer_config.json'):
        if not os.path.exists(os.path.join(d, fn)):
            os.symlink(os.path.join(REAL, fn), os.path.join(d, fn))
    w = {}
    lm, vt = 'model.language_model.', 'model.vision_tower.'
    _nvfp4(w, lm + 'embed_tokens', rn(V, H))
    _nvfp4(w, 'lm_head', rn(V, H, std=H ** -0.5))
    w[lm + 'norm.weight'] = (1 + rn(H, std=0.1)).bfloat16()
    for i in range(L):
        p = f'{lm}layers.{i}.'
        attn = {'q_proj': rn(NH * HD, H), 'k_proj': rn(NKV * HD, H), 'v_proj': rn(NKV * HD, H),
                'gate_proj': rn(NH * HD, H)}
        ws2 = max(float(x.abs().amax()) for x in attn.values()) * H ** -0.5 / (448 * 6)  # one ws2: fused q|k|v|gate
        for n, x in attn.items():
            w[p + f'self_attn.{n}.weight'], w[p + f'self_attn.{n}.weight_scale'] = kref.nvfp4_quant(x * H ** -0.5,
                                                                                                    1 / ws2)
            w[p + f'self_attn.{n}.weight_scale_2'] = torch.tensor([ws2])
        _nvfp4(w, p + 'self_attn.o_proj', rn(H, NH * HD, std=(NH * HD) ** -0.5))
        gu = rn(2 * FFN, H, std=H ** -0.5)
        ws2 = float(gu.abs().amax()) / (448 * 6)
        for n, x in (('gate_proj', gu[:FFN]), ('up_proj', gu[FFN:])):
            w[p + f'mlp.{n}.weight'], w[p + f'mlp.{n}.weight_scale'] = kref.nvfp4_quant(x, 1 / ws2)
            w[p + f'mlp.{n}.weight_scale_2'] = torch.tensor(ws2)
            w[p + f'mlp.{n}.input_scale'] = torch.tensor(1.0)
        _nvfp4(w, p + 'mlp.down_proj', rn(H, FFN, std=FFN ** -0.5))
        w[p + 'mlp.down_proj.input_scale'] = torch.tensor(1.0)
        for n in ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm',
                  'post_feedforward_layernorm'):
            w[p + n + '.weight'] = rn(H, std=0.1).bfloat16()
    w[vt + 'patch_embedder.patch_embedding.weight'] = rn(VW, 1176, std=1176 ** -0.5).bfloat16()
    w[vt + 'patch_embedder.position_embedding_table.weight'] = rn(1024, VW, std=0.1).bfloat16()
    for n in ('ln_pre', 'ln_post'):
        w[vt + n + '.weight'], w[vt + n + '.bias'] = (1 + rn(VW, std=0.1)).bfloat16(), rn(VW, std=0.1).bfloat16()
    for i in range(VL):
        p = f'{vt}layers.{i}.'
        for n in ('q_proj', 'k_proj', 'v_proj', 'proj'):
            _mxfp8(w, p + 'attn.' + n, rn(VW, VW, std=VW ** -0.5))
            w[p + f'attn.{n}.bias'] = rn(VW, std=0.02).bfloat16()
        _nvfp4(w, p + 'mlp.fc1', rn(VFFN, VW, std=VW ** -0.5))
        w[p + 'mlp.fc1.bias'] = rn(VFFN, std=0.02).bfloat16()
        _mxfp8(w, p + 'mlp.fc2', rn(VW, VFFN, std=VFFN ** -0.5))
        w[p + 'mlp.fc2.bias'] = rn(VW, std=0.02).bfloat16()
        for n in ('norm1', 'norm2'):
            w[p + n + '.weight'], w[p + n + '.bias'] = (1 + rn(VW, std=0.1)).bfloat16(), rn(VW, std=0.1).bfloat16()
    w['model.vision_adapter.fc1.weight'] = rn(AD, 4 * VW, std=(4 * VW) ** -0.5).bfloat16()
    w['model.vision_adapter.fc2.weight'] = rn(AD, AD, std=AD ** -0.5).bfloat16()
    w['model.vision_projection.weight'] = rn(H, AD, std=AD ** -0.5).bfloat16()
    w = {k: x.contiguous() for k, x in w.items()}
    save_file(w, os.path.join(d, 'model.safetensors'))
    with open(os.path.join(d, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'weight_map': {k: 'model.safetensors' for k in w}}, f)
    e = {}
    for i in range(L):
        for kind in ('attn', 'mlp'):
            vec = rn(H)
            e[f'V.layers.{i}.{kind}.V'] = (vec / vec.norm()).view(H, 1).contiguous()
            e[f'V.layers.{i}.{kind}.s'] = torch.tensor(1.0)
    edit = os.path.join(d, 'edit.safetensors')
    save_file(e, edit)
    return d, edit


DRAFTER = os.environ.get('MG_DRAFTER', REAL + '-assistant')
DFFN, DNQ, DRANK = 512, 8, 32


def make_drafter(d, seed=1):
    """A tiny DFlash-2 drafter for the tiny target (phase 3): the real config with hidden 256, 8 Q heads, FFN 512,
    selector rank 32 (5 layers, 8 KV heads x 128, block 16, taps 1/13/25/37/49 kept: kvpool's 'dwin' layout).
    Random weights in the real formats (NVFP4 linears, BF16 conv / norms / selector). -> d."""
    os.makedirs(d, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s, std=1.0: torch.randn(*s, generator=g) * std  # noqa: E731
    with open(os.path.join(DRAFTER, 'config.json')) as f:
        c = json.load(f)
    c.update(hidden_size=H, num_attention_heads=DNQ, intermediate_size=DFFN)
    c['dflash_config']['selector_rank'] = DRANK
    with open(os.path.join(d, 'config.json'), 'w') as f:
        json.dump(c, f)
    w, ng = {}, H // 16
    _nvfp4(w, 'fc', rn(H, 5 * H, std=(5 * H) ** -0.5))
    for n in ('norm', 'hidden_norm'):
        w[n + '.weight'] = (1 + rn(H, std=0.1)).bfloat16()
    for i in range(5):
        p = f'layers.{i}.'
        for n, (o, k) in {'q_proj': (DNQ * HD, H), 'k_proj': (8 * HD, H), 'v_proj': (8 * HD, H),
                          'o_proj': (H, DNQ * HD), 'gate_proj': (DFFN, H), 'up_proj': (DFFN, H),
                          'down_proj': (H, DFFN)}.items():
            _nvfp4(w, p + ('mlp.' if n in ('gate_proj', 'up_proj', 'down_proj') else 'self_attn.') + n,
                   rn(o, k, std=k ** -0.5))
        for n in ('attention_conv', 'mlp_conv'):
            w[p + n + '.base_kernel'] = torch.stack([torch.stack([1 + rn(H, std=0.1), rn(H, std=0.1)])] * 2) \
                .bfloat16()
            w[p + n + '.kernel_projection.weight'] = rn(4 * ng, H, std=0.01 * H ** -0.5).bfloat16()
        for n in ('input_layernorm', 'post_attention_layernorm'):
            w[p + n + '.weight'] = (1 + rn(H, std=0.1)).bfloat16()
        for n in ('q_norm', 'k_norm'):
            w[p + f'self_attn.{n}.weight'] = (1 + rn(HD, std=0.1)).bfloat16()
    w['candidate_selector.hidden_projection.weight'] = rn(DRANK, H, std=H ** -0.5).bfloat16()
    w['candidate_selector.predecessor_codebook'] = rn(V, DRANK, std=0.3).bfloat16()
    w['candidate_selector.successor_codebook'] = rn(V, DRANK, std=0.3).bfloat16()
    save_file({k: x.contiguous() for k, x in w.items()}, os.path.join(d, 'model.safetensors'))
    return d
