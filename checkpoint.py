"""Checkpoint facts from the files alone: config.json, hf_quant_config.json, qat_quantization_spec.json,
processor_config.json and the safetensors headers (no tensor data is read). tests/test_level0_checkpoint.py pins the
numbers ARCHITECTURE.md §2 quotes."""
import glob
import json
import os
import struct

DTYPE_BYTES = {'U8': 1, 'I8': 1, 'F8_E4M3': 1, 'F8_E5M2': 1, 'BF16': 2, 'F16': 2, 'F32': 4, 'I32': 4, 'I64': 8}
SCALE_SUFFIXES = ('weight_scale', 'weight_scale_2', 'weight_scale_inv', 'input_scale')


def load_json(model_dir, name):
    with open(os.path.join(model_dir, name)) as f:
        return json.load(f)


def read_header(path):
    """One safetensors file's header: {name: {'dtype', 'shape', 'data_offsets'}} (without '__metadata__')."""
    with open(path, 'rb') as f:
        (n,) = struct.unpack('<Q', f.read(8))
        if n > 100 << 20:
            raise ValueError(f'{path}: header length {n} is not plausible')
        h = json.loads(f.read(n))
    h.pop('__metadata__', None)
    return h


def headers(model_dir):
    """All shards' headers merged, each entry with its 'file' added."""
    out = {}
    for path in sorted(glob.glob(os.path.join(model_dir, '*.safetensors'))):
        for k, v in read_header(path).items():
            if k in out:
                raise ValueError(f'tensor {k} appears in two shards')
            out[k] = dict(v, file=os.path.basename(path))
    return out


def nbytes(entry):
    n = DTYPE_BYTES[entry['dtype']]
    for s in entry['shape']:
        n *= s
    return n


def is_nvfp4_packed(name, hdr):
    """A U8 weight with an fp8 block scale is NVFP4: two e2m1 codes per byte."""
    return hdr[name]['dtype'] == 'U8' and name.endswith('weight') and (name + '_scale') in hdr \
        and hdr[name + '_scale']['dtype'] == 'F8_E4M3'


def n_params(name, hdr):
    """Logical weight elements (0 for scales)."""
    if name.endswith(SCALE_SUFFIXES):
        return 0
    n = 1
    for s in hdr[name]['shape']:
        n *= s
    return n * 2 if is_nvfp4_packed(name, hdr) else n


def group(name):
    """Coarse part of the target checkpoint a tensor belongs to."""
    if 'vision_tower' in name:
        return 'vision'
    if 'vision_adapter' in name or 'vision_projection' in name:
        return 'adapter'
    if 'embed_tokens' in name:
        return 'embed'
    if name.startswith('lm_head'):
        return 'lm_head'
    if '.layers.' in name:
        return 'layers'
    return 'other'  # final norm


def summarize(model_dir):
    """{group: (params, bytes)} over every tensor in the checkpoint."""
    hdr = headers(model_dir)
    out = {}
    for k, v in hdr.items():
        p, b = out.get(group(k), (0, 0))
        out[group(k)] = (p + n_params(k, hdr), b + nbytes(v))
    return out


def weight_format(prefix, hdr):
    """'nvfp4' | 'mxfp8' | 'bf16' for one linear's weight, from the tensors present."""
    w = hdr[prefix + '.weight']
    if is_nvfp4_packed(prefix + '.weight', hdr):
        return 'nvfp4'
    if w['dtype'] == 'F8_E4M3' and (prefix + '.weight_scale_inv') in hdr:
        return 'mxfp8'
    return w['dtype'].lower()


def text_config(model_dir):
    return load_json(model_dir, 'config.json')['text_config']


def global_layers(tc):
    return [i for i, t in enumerate(tc['layer_types']) if t == 'full_attention']
