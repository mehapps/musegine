"""Level 0: the checkpoint facts ARCHITECTURE.md §2 relies on, from config files and safetensors headers."""
import os

import pytest
from safetensors import safe_open

import checkpoint as ck

MODELS = os.environ.get('MG_MODELS', os.path.expanduser('~/llm/models'))
TARGET = os.path.join(MODELS, 'Muse-Glimmer-1.5-30B-NVFP4')
DRAFTER = os.path.join(MODELS, 'Muse-Glimmer-1.5-30B-NVFP4-assistant')
pytestmark = pytest.mark.skipif(not os.path.isdir(TARGET), reason='checkpoint not downloaded')


@pytest.fixture(scope='module')
def hdr():
    return ck.headers(TARGET)


def test_text_config():
    c = ck.load_json(TARGET, 'config.json')
    tc = c['text_config']
    assert (tc['num_hidden_layers'], tc['hidden_size'], tc['intermediate_size']) == (52, 6656, 19968)
    assert (tc['num_attention_heads'], tc['num_key_value_heads'], tc['head_dim']) == (32, 2, 128)
    assert tc['layer_types'] == ['sliding_attention'] * 3 * 1 + ['full_attention'] + \
        (['sliding_attention'] * 3 + ['full_attention']) * 12
    assert ck.global_layers(tc) == list(range(3, 52, 4))
    assert all((th == 0) == (t == 'full_attention') for th, t in zip(tc['layer_rope_theta'], tc['layer_types']))
    assert {th for th in tc['layer_rope_theta'] if th} == {500000.0}
    assert tc['sliding_window'] == 2048 and tc['max_position_embeddings'] == 1048576
    assert (tc['rms_norm_eps'], tc['post_norm_eps'], tc['qk_scale_factor']) == (1e-5, 1e-8, 3.87)
    assert tc['final_logit_softcapping'] == 20.0 and abs(tc['output_multiplier'] - 26 ** -0.5) < 1e-15
    assert tc['vocab_size'] == 202048 and not tc['tie_word_embeddings']
    assert (tc['bos_token_id'], tc['eos_token_id'], tc['pad_token_id']) == (200000, 200001, 200018)
    assert (c['image_token_id'], c['video_token_id']) == (200092, 200091)
    g = ck.load_json(TARGET, 'generation_config.json')
    assert g['eos_token_id'] == [200001, 200008] and (g['temperature'], g['top_p'], g['top_k']) == (1.0, 0.95, 64)


def test_vision_config():
    vc = ck.load_json(TARGET, 'config.json')['vision_config']
    assert (vc['num_hidden_layers'], vc['hidden_size'], vc['num_attention_heads'], vc['intermediate_size']) == \
        (50, 1536, 16, 8960)
    assert (vc['patch_size'], vc['patch_temporal'], vc['merge_size']) == (14, 2, 2)
    assert (vc['pos_emb_height'], vc['pos_emb_width'], vc['rope_parameters']['rope_theta']) == (32, 32, 10000.0)
    full = [i for i, t in enumerate(vc['layer_types']) if t == 'full_attention']
    assert full == list(range(3, 48, 4)) + [49] and len(full) == 13
    assert vc['use_ij_pos_encoding'] is True and vc['video_compression_ratio'] == 4


def test_processor_config():
    p = ck.load_json(TARGET, 'processor_config.json')
    im, vid = p['image_processor'], p['video_processor']
    assert (im['max_image_tokens'], im['patch_size'], im['merge_size'], im['temporal_patch_size']) == (4096, 14, 2, 2)
    assert im['resample'] == 1 and vid['resample'] == 1  # PIL LANCZOS
    assert im['image_mean'] == im['image_std'] == [0.5] * 3
    assert (vid['fps'], vid['num_frames'], vid['max_video_frame_tokens'], vid['video_compression_ratio']) == \
        (2.0, 600, 256, 4)


def test_quant_config(hdr):
    q = ck.load_json(TARGET, 'hf_quant_config.json')['quantization']
    assert q['quant_algo'] == 'MIXED_PRECISION' and q['kv_cache_quant_algo'] is None
    spec = ck.load_json(TARGET, 'qat_quantization_spec.json')
    assert spec['global_nope_layer_indices'] == list(range(3, 52, 4))
    assert spec['weights']['block_size'] == 16 and spec['weights']['block_scale_format'] == 'fp8_e4m3fn'
    L = 'model.language_model.layers.7.'
    for m in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.gate_proj', 'self_attn.o_proj',
              'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'):
        assert ck.weight_format(L + m, hdr) == 'nvfp4'
    assert ck.weight_format('model.language_model.embed_tokens', hdr) == 'nvfp4'
    assert ck.weight_format('lm_head', hdr) == 'nvfp4'
    # W4A4 = the MLP has static input scales; attention / embed / lm_head (W4A16) have none
    names = set(hdr)
    for i in range(52):
        p = f'model.language_model.layers.{i}.'
        assert all(p + f'mlp.{m}.input_scale' in names for m in ('gate_proj', 'up_proj', 'down_proj'))
        assert not any(k.startswith(p + 'self_attn.') and k.endswith('input_scale') for k in names)
    V = 'model.vision_tower.layers.0.'
    for m in ('attn.q_proj', 'attn.k_proj', 'attn.v_proj', 'attn.proj', 'mlp.fc2'):
        assert ck.weight_format(V + m, hdr) == 'mxfp8'
        assert hdr[V + m + '.weight_scale_inv']['shape'][1] * 32 == hdr[V + m + '.weight']['shape'][1]
    assert ck.weight_format(V + 'mlp.fc1', hdr) == 'nvfp4'
    for m in ('model.vision_adapter.fc1', 'model.vision_adapter.fc2', 'model.vision_projection',
              'model.vision_tower.patch_embedder.patch_embedding'):
        assert ck.weight_format(m, hdr) == 'bf16'


def test_shared_global_scales(hdr):
    """weight_scale_2 is one value across [q, k, v, gate] and across [gate, up] (so each group is one GEMM)."""
    files = {}
    for i in (0, 3, 28, 51):
        p = f'model.language_model.layers.{i}.'
        groups = (['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.gate_proj'],
                  ['mlp.gate_proj', 'mlp.up_proj'])
        for g in groups:
            vals = set()
            for m in g:
                k = p + m + '.weight_scale_2'
                f = files.setdefault(hdr[k]['file'], safe_open(os.path.join(TARGET, hdr[k]['file']), 'pt'))
                vals.add(f.get_tensor(k).item())
            assert len(vals) == 1, (i, g, vals)


def test_sizes(hdr):
    s = ck.summarize(TARGET)
    p = {g: v[0] for g, v in s.items()}
    b = {g: v[1] for g, v in s.items()}
    assert p['layers'] == 52 * ((4096 + 256 + 256 + 4096) * 6656 + 6656 * 4096 + 3 * 19968 * 6656 + 4 * 6656)
    assert p['embed'] == p['lm_head'] == 202048 * 6656
    text = p['layers'] + p['embed'] + p['lm_head'] + p['other']
    assert round(text / 1e9, 2) == 27.85
    assert round(p['vision'] / 1e9, 2) == 1.85
    assert round(p['adapter'] / 1e9, 3) == 0.069  # params; 0.138 GB is its BF16 bytes
    assert round(sum(p.values()) / 1e9, 2) == 29.78
    assert round(sum(b.values()) / 1e9, 2) == 17.40
    assert round((b['layers'] + b['lm_head']) / 1e9, 2) == 14.91  # one text decode step's weight read
    assert round(b['layers'] / 1e9, 3) == 14.157 and round(b['lm_head'] / 1e9, 3) == 0.756
    assert round(b['vision'] / 1e9, 3) == 1.592 and round(b['adapter'] / 1e9, 3) == 0.138


def test_drafter():
    c = ck.load_json(DRAFTER, 'config.json')
    d = c['dflash_config']
    assert c['architectures'] == ['DFlash2DraftModel'] and c['num_hidden_layers'] == 5
    assert (c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads'], c['intermediate_size']) == \
        (6656, 32, 8, 19968)
    assert (d['block_size'], d['mask_token_id'], d['target_layer_ids']) == (16, 201818, [1, 13, 25, 37, 49])
    assert (d['selector_rank'], d['selector_top_k']) == (256, 16)
    assert c['is_causal'] is False and c['sliding_window'] == 2048
    assert c['quantization_config']['quant_algo'] == 'W4A16_NVFP4'
    hdr = ck.headers(DRAFTER)
    assert not any('embed_tokens' in k or k.startswith('lm_head') for k in hdr)  # shares the target's
    assert hdr['fc.weight']['shape'] == [6656, 5 * 6656 // 2] and ck.is_nvfp4_packed('fc.weight', hdr)
    n = sum(ck.n_params(k, hdr) for k in hdr)
    assert round(n / 1e9, 2) == 2.77
    assert round(sum(ck.nbytes(v) for v in hdr.values()) / 1e9, 2) == 1.87
