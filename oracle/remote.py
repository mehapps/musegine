"""Read single tensors out of a Hugging Face safetensors repo with HTTP Range requests (header first, then only the
bytes of the tensors asked for), so no full shard is ever downloaded.

    r = Remote("meta-models/Muse-Glimmer-1.5-30B", revision)
    w = r.tensor("model.language_model.layers.0.self_attn.o_proj.weight")   # torch tensor, stored dtype
"""

import json
import struct
import time
import urllib.request

import torch

_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8,
           "F8_E4M3": torch.float8_e4m3fn, "I64": torch.int64, "I32": torch.int32}
CHUNK = 16 << 20


def _get(url, start, end, tries=8):
    """Bytes [start, end) of url, retried with backoff (resuming a partial read)."""
    out = bytearray()
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start + len(out)}-{end - 1}",
                                                       "User-Agent": "musegine-oracle"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206 and not (resp.status == 200 and start + len(out) == 0):
                    raise OSError(f"range not honored: HTTP {resp.status}")
                while len(out) < end - start:
                    b = resp.read(min(CHUNK, end - start - len(out)))
                    if not b:
                        break
                    out += b
            if len(out) == end - start:
                return bytes(out)
        except OSError as e:  # URLError, timeouts and resets are OSErrors
            if attempt == tries - 1:
                raise
            print(f"range retry {attempt + 1}: {e}", flush=True)
        time.sleep(min(60, 2 ** attempt))
    raise OSError(f"short read {len(out)} of {end - start} bytes from {url}")


class Remote:
    def __init__(self, repo, revision="main"):
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        self.headers = {}
        self.weight_map = json.loads(self._small("model.safetensors.index.json"))["weight_map"]

    def _small(self, name):
        with urllib.request.urlopen(urllib.request.Request(self.base + name, headers={"User-Agent": "musegine-oracle"}),
                                    timeout=60) as resp:
            return resp.read()

    def header(self, shard):
        if shard not in self.headers:
            n = struct.unpack("<Q", _get(self.base + shard, 0, 8))[0]
            h = json.loads(_get(self.base + shard, 8, 8 + n))
            h.pop("__metadata__", None)
            self.headers[shard] = (h, 8 + n)
        return self.headers[shard]

    def meta(self, name):
        h, base = self.header(self.weight_map[name])
        return h[name], base

    def tensor(self, name):
        meta, base = self.meta(name)
        s, e = meta["data_offsets"]
        raw = _get(self.base + self.weight_map[name], base + s, base + e)
        return torch.frombuffer(bytearray(raw), dtype=_DTYPES[meta["dtype"]]).reshape(meta["shape"])
