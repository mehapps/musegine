"""Global-KV page pool, prefix tree, window snapshots, GPU-parked states and the SSD tier (ARCHITECTURE §5).

Interface the engine uses (engine_api.PrefixCache is the scheduler-side summary of it):

    pool = KVPool(n_tokens, dev, wid=weights_id(dirs), edit=edit_id(path), cache_dir=..., io=HostIO())
    keys = engine_api.cache_keys(prompt)     # tree keys (list or int64 tensor): token ids, media pads -> negatives
    tbl = pool.new_table(); pool.reserve(tbl, n) / pool.release(tbl) / pool.can_admit(n, tbl) / pool.fork(tbl, P)
    pool.t[name]                             # device tensors the kernels read through tbl.t: [pages, G, PAGE, NKV, b]
                                             # (MG_KV_LAYOUT=layer, default) or [pages, PAGE, G, NKV, b] (=token)
    pool.publish(tbl, keys, n, keep)         # full pages of keys[:n] into the tree (keep: spill to SSD on eviction)
    pool.match(keys) -> (tbl, n)             # longest cached page prefix (GPU, else read from SSD extents)
    pool.park(tbl, keys, state, keep)        # GPU-parked state at P = len(keys) (end of prompt / end of reply)
    pool.release_parked(nbytes)              # VRAM pressure: LRU parks out (dominated -> dropped, keep -> SSD)
    pool.save_state(tbl, keys, state)        # SSD window snapshot at P = len(keys) (mid-prompt, cache_control, B)
    pool.restore_point(keys, upto) -> (S, src)   # deepest usable restore point, index only (scheduler cost)
    pool.restore(keys, upto) -> (tbl, S, state)  # load it; the engine copies state into its rings, prefills keys[S:]
    pool.deepest(keys, upto)                 # deepest saved SSD state (snap_next's `last`; parks don't count)
    snap_next(L, P, a, last, B, hints=...)   # next snapshot position of a prefill (prefill chunks end there)
    pool.poll() each engine step; pool.close() at shutdown (kept parks -> SSD, queued writes land).

State = {'win': [min(P, W), 39, 2, NKV, HD] bf16 (sliding K post-RoPE / V for positions [P - rows, P)),
         'dwin': [min(P, W), 5, 2, 8, HD] bf16 (drafter window; optional), 'logits': [VOCAB] fp32 (parks only)}.
A state at S == len(keys) restored from SSD has no logits: the engine recomputes position S - 1, whose sliding
queries see only keys [S - 2048, S - 1], all inside the window.

Prefix tree: chain-hashed full pages, key_i = H(key_{i-1}, token keys of page i), key_0 = H(weights id, edit id,
FORMAT) (lesson 1). The cache holds one ref on every published page; a page nobody else references is evictable (LRU,
deepest first) and is spilled to SSD first if it was published with keep=True (kept pages are also written with every
SSD state and kept park, so a restart finds them). Nodes exist for GPU-resident pages; SSD presence is the extent index
(page key -> file, slot). Tokens are re-checked on every hit.

SSD (cache_dir/<root hex>/): pages in extents of <= 16 consecutive pages of one chain (`<last page key>.ext`, spilled
as a run inside one 16-page group of depth), states as `<P>-<key>.state`. Header (MAGIC, json with kind / weights /
edit / FORMAT / keys, tensor table) + 64-byte aligned tensors + crc32 of everything; written to .tmp then renamed; a
torn, corrupt or mismatching file is deleted when read. One LRU (mtime) over every file under cache_dir (other roots go
first), capped at cap_gb, never writing below min_free_gb free. One server process per cache dir.
Writes never block on the disk: tensors are copied to host by HostIO on the caller's thread (index updated at once),
handed to the writer thread only once that copy has landed (checked on the main thread), and freed on the main thread;
the writer thread makes no CUDA calls (lesson 3). A restore of a queued file reads its host copy. Reads go first: the
writer pauses between tensors while one runs. Host bytes in flight are capped (pin_mb).
"""
import collections
import hashlib
import heapq
import json
import math
import os
import queue
import shutil
import struct
import threading
import time
import zlib
from contextlib import contextmanager

import torch

PAGE, EXTENT = 256, 16                # tokens per page; pages per SSD extent (15.3 MB, 4,096 tokens)
G, NKV, HD = 13, 2, 128               # global layers, KV heads, head dim (§2)
SW, W = 39, 2048                      # sliding layers, window
DL, DKV = 5, 8                        # drafter layers, KV heads
VOCAB = 202048
F8, BF = torch.float8_e4m3fn, torch.bfloat16
# per token, one row per page slot: NVFP4 K (after qk-norm) / V, e2m1 codes 2 per byte (low nibble first) + one e4m3
# scale per 16 dims, global scale fixed at 1.0 (§2 "KV cache")
PAGE_LAYOUT = {'k': ((G, NKV, HD // 2), torch.uint8), 'ks': ((G, NKV, HD // 16), F8),
               'v': ((G, NKV, HD // 2), torch.uint8), 'vs': ((G, NKV, HD // 16), F8)}
KV_BYTES = sum(math.prod(s) * dt.itemsize for s, dt in PAGE_LAYOUT.values())  # 3,744 B per token
STATE_LAYOUT = {'win': ((SW, 2, NKV, HD), BF), 'dwin': ((DL, 2, DKV, HD), BF)}  # per window row; + 'logits' [VOCAB] fp32
# decode attn r7: 'layer' (default) keeps one global layer's keys of a page contiguous ([page][layer][slot][head]), so a
# decode / prefill read of one layer is a 32 KB span of codes + 4 KB of scales per page instead of 128 B every 1,664 B
# (and half-used 32 B scale sectors); 'token' = the layout before r7 ([page][slot][layer][head]). Same bytes per token.
LAYOUT = os.environ.get('MG_KV_LAYOUT', 'layer')
assert LAYOUT in ('layer', 'token'), 'MG_KV_LAYOUT: layer | token'
FORMAT = f'glimmer15-g{G}nvfp4u-page{PAGE}-sw{SW}w{W}-df{DL}x{DKV}-ext{EXTENT}-f1' + ('-lm' if LAYOUT == 'layer' else '')
#                                                                                     (bump on any payload/math change)


def page_shape(s, lmaj):
    """Device / extent shape of one page of a PAGE_LAYOUT row s = (G, NKV, b)."""
    return (s[0], PAGE, *s[1:]) if lmaj else (PAGE, *s)

CACHE_DIR = os.environ.get('MG_CACHE_DIR', os.path.expanduser('~/llm/musecache'))
CACHE_GB = float(os.environ.get('MG_CACHE_GB', 512))          # decision 14.10
MIN_FREE_GB = float(os.environ.get('MG_CACHE_MIN_FREE_GB', 30))
PIN_MB = int(os.environ.get('MG_CACHE_PIN_MB', 512))          # host bytes of queued writes before the caller waits (§4)
SNAP_EVERY = int(os.environ.get('MG_SNAP_EVERY', 16384))
SNAP_MIN = int(os.environ.get('MG_SNAP_MIN', 2048))
MAGIC = b'MGKV1\n'
ALIGN = 64


def H(*parts):
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(p)
    return h.digest()


def _k(keys):
    """Tree keys as an int64 cpu tensor (engine_api.cache_keys gives a list)."""
    return keys if isinstance(keys, torch.Tensor) else torch.tensor(keys, dtype=torch.int64)


def snap_next(L, P, a, last, B, every=SNAP_EVERY, hints=(), snap_min=SNAP_MIN):
    """The 2026-11-28 snapshot rule (inkgine/qwengine), plus cache_control hints (§5 rule 4). A prompt of L tokens is read
    from P (restored prefix) and is at a; last = the deepest saved SSD state that prefixes it (pool.deepest; a park
    doesn't count), B = where the newest message starts. -> the next snapshot position p >= a (p < L: the prompt end is
    parked as usual), or None. The read up to B snapshots at B if since = B - last >= every there; a read of >= every
    tokens before B (or the whole read, with no B in it) also snapshots every `every` tokens of since; the part after B
    only if it is >= every tokens long. hints (Anthropic cache_control breakpoints) are extra positions in
    (last, L), >= snap_min. Prefill chunks end on these positions. The caller sets last = p even when the write is
    skipped (no room), so the schedule moves on instead of retrying every chunk (lesson 2)."""
    h = min((x for x in hints if max(a, last + 1, snap_min) <= x < L), default=None)
    B = B if B is not None and P < B < L else None
    p = None
    if B is not None and a <= B:
        if B - P >= every and (q := max(last + every, a)) < B:
            p = q
        elif B - last >= every:
            p = B
        else:
            q = max(last + every, a)
            p = q if L - B >= every and q < L else None
    else:
        q, start = max(last + every, a), P if B is None else B
        p = q if L - start >= every and q < L else None
    return min((x for x in (p, h) if x is not None), default=None)


def edit_id(path):
    """blake2b of the edit file (MG_EDIT), '' when stock: joins the cache key (§3.4)."""
    if not path:
        return ''
    with open(path, 'rb') as f:
        return hashlib.blake2b(f.read(), digest_size=16).hexdigest()


def weights_id(model_dirs, cache_dir=CACHE_DIR):
    """blake2b of every *.safetensors + config/tokenizer file in model_dirs (target and drafter: the drafter window is
    cached too). Memoized in cache_dir by (dir, name, size, mtime_ns, inode), so only the first start after a weights
    change pays the read."""
    files = sorted(os.path.join(d, f) for d in model_dirs for f in os.listdir(d)
                   if f.endswith('.safetensors') or f in ('config.json', 'tokenizer.json'))
    stat = [[f, s.st_size, s.st_mtime_ns, s.st_ino] for f in files for s in [os.stat(f)]]
    memo = os.path.join(cache_dir, 'weights_id.json')
    try:
        with open(memo) as fh:
            m = json.load(fh)
        if m['stat'] == stat:
            return m['id']
    except (OSError, ValueError, KeyError, TypeError):
        pass
    h = hashlib.blake2b(digest_size=16)
    for f in files:
        h.update(os.path.basename(f).encode())
        with open(f, 'rb') as fh:
            while b := fh.read(16 << 20):
                h.update(b)
    os.makedirs(cache_dir, exist_ok=True)
    with open(memo + '.tmp', 'w') as fh:
        json.dump({'stat': stat, 'id': h.hexdigest()}, fh)
    os.replace(memo + '.tmp', memo)
    return h.hexdigest()


def check_state(state, P):
    """-> None if state is a valid window snapshot at P, else the reason."""
    rows = min(P, W)
    if 'win' not in state:
        return 'no win'
    for n, v in state.items():
        want = (rows, *STATE_LAYOUT[n][0]) if n in STATE_LAYOUT else (VOCAB,) if n == 'logits' else None
        dt = STATE_LAYOUT[n][1] if n in STATE_LAYOUT else torch.float32
        if want is None or tuple(v.shape) != want or v.dtype != dt:
            return f'{n}: {tuple(v.shape)} {v.dtype}, want {want} {dt}'
    return None


class HostIO:
    """Host <-> device copies, all called on the main thread. This is the CPU version; the engine's CUDA one gives
    exact-size cudaHostAlloc buffers (lesson 7), copies on the current stream with non_blocking, ready(block) = event
    query / synchronize, and keeps a source buffer of to_device alive until its copy has landed."""

    def empty(self, nbytes):
        return torch.empty(nbytes, dtype=torch.uint8)

    def to_host(self, tensors):
        """{name: device tensor} -> ({name: host tensor}, ready): views of one buffer, 64-byte aligned slots. ready is
        None (copied) or ready(block) -> bool (the copy has landed; block waits for it)."""
        buf, out, o = self.empty(sum(_pad(_nb(v)) for v in tensors.values())), {}, 0
        for k, v in tensors.items():
            out[k] = buf[o:o + _nb(v)].view(v.dtype).view(v.shape)
            out[k].copy_(v)
            o += _pad(_nb(v))
        return out, None

    def to_device(self, dst, src):
        dst.copy_(src)


def _nb(v):
    return v.numel() * v.element_size()


def _pad(n):
    return -(-n // ALIGN) * ALIGN


def _u8(x):
    return x.view(torch.uint8) if x.dtype == F8 else x  # (no float8 index/equal kernels on cpu)


def _size(tensors):
    return sum(_pad(_nb(v)) for v in tensors.values()) + 8192  # estimate until written (header <= 8 KiB)


def _write(path, meta, tensors, pause=None):
    """MAGIC + header length + json header (padded) + raw tensors (each padded) + crc32 of everything before it, to a
    .tmp, then an atomic rename. No fsync: a file torn by a power loss fails its checksum and is deleted on read.
    pause(): called before each tensor (reads go first). Writer thread: no CUDA calls."""
    hb = json.dumps(dict(meta, t=[(k, str(v.dtype).split('.')[-1], list(v.shape)) for k, v in tensors.items()])).encode()
    hb += b' ' * (_pad(len(MAGIC) + 4 + len(hb)) - len(MAGIC) - 4 - len(hb))
    tmp, crc = f'{path}.{os.getpid()}.tmp', 0
    with open(tmp, 'wb') as f:
        for v in [MAGIC, struct.pack('<I', len(hb)), hb] + list(tensors.values()):
            if pause is not None:
                pause()
            b = v if isinstance(v, bytes) else v.reshape(-1).view(torch.uint8).numpy()
            crc = zlib.crc32(b, crc)
            f.write(b)
            if (z := _pad(len(b)) - len(b)) and not isinstance(v, bytes):
                crc = zlib.crc32(bytes(z), crc)
                f.write(bytes(z))
        f.write(struct.pack('<I', crc))
    os.replace(tmp, path)


def _read_file(path, buf):
    """Reader thread: the whole file into buf (host uint8, allocated by the caller) -> (meta, {name: view of buf}), or
    None if it is missing, short, torn or corrupt (the caller deletes it). File I/O and crc32 release the GIL."""
    try:
        with open(path, 'rb') as f:
            n = len(buf)
            mv = memoryview(buf.numpy())
            if f.readinto(mv) != n or f.read(1) or n < len(MAGIC) + 8 or mv[:len(MAGIC)] != MAGIC:
                return None
        o = len(MAGIC) + 4 + struct.unpack_from('<I', mv, len(MAGIC))[0]
        if o > n - 4 or zlib.crc32(mv[:n - 4]) != struct.unpack_from('<I', mv, n - 4)[0]:
            return None
        meta, out = json.loads(bytes(mv[len(MAGIC) + 4:o])), {}
        for name, dt, shape in meta.pop('t'):
            dtype = getattr(torch, dt)
            nb = math.prod(shape) * dtype.itemsize
            if o + nb > n - 4:
                return None
            out[name] = buf[o:o + nb].view(dtype).view(shape)
            o += _pad(nb)
        return (meta, out) if o == n - 4 else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return None


def _read_meta(path):
    """Header only (startup index of extents) -> meta, or None."""
    try:
        with open(path, 'rb') as f:
            head = f.read(len(MAGIC) + 4)
            if head[:len(MAGIC)] != MAGIC:
                return None
            return json.loads(f.read(struct.unpack_from('<I', head, len(MAGIC))[0]))
    except (OSError, ValueError, struct.error):
        return None


class _Item:
    """A queued write: its host copy stays here (and is freed on the main thread) until _settle."""
    __slots__ = ('path', 'meta', 'tensors', 'ready', 'queued', 'done', 'ok')

    def __init__(self, path, meta, tensors, ready):
        self.path, self.meta, self.tensors, self.ready = path, meta, tensors, ready
        self.queued, self.done, self.ok = False, threading.Event(), False


def _writer_loop(q, pause):
    """The disk writer thread. No CUDA calls: items arrive with their host copy landed (the main thread checked
    ready()), and it drops its reference to an item before signalling done, so host buffers are freed on the main
    thread."""
    while (it := q.get()) is not None:
        try:
            _write(it.path, it.meta, it.tensors, pause)
            it.ok = True
        except Exception as e:  # (ENOSPC, EIO, ...): no file, never a failed request
            print(f'cache write skipped: {type(e).__name__}: {e}'[:200], flush=True)
            try:
                os.remove(f'{it.path}.{os.getpid()}.tmp')
            except OSError:
                pass
        done = it.done
        del it
        done.set()


class _Read:
    __slots__ = ('path', 'buf', 'r', 'done')

    def __init__(self, path, buf):
        self.path, self.buf, self.r, self.done = path, buf, None, threading.Event()


def _reader_loop(q):
    """A reader thread: file I/O and crc only; it drops its reference before done, so buffers are freed on the main
    thread (as the writer)."""
    while (it := q.get()) is not None:
        it.r = _read_file(it.path, it.buf)
        done = it.done
        del it
        done.set()


class Table:
    """A sequence's page table: host list + a fixed-address device copy (CUDA-graph safe; unused entries = page 0)."""

    def __init__(self, pool):
        self.pages, self.t = [], torch.zeros(pool.n, dtype=torch.long, device=pool.dev)


class Node:
    __slots__ = ('key', 'pkey', 'keys', 'depth', 'page', 'used', 'keep')

    def __init__(self, key, pkey, keys, depth, page):
        self.key, self.pkey, self.keys, self.depth, self.page, self.used, self.keep = key, pkey, keys, depth, page, 0, False


class Park:
    """A GPU-parked state at P: its own table over [0, P) (shared pages + a private partial page) and device tensors."""
    __slots__ = ('P', 'keys', 'tbl', 'state', 'used', 'keep', 'nbytes', 'pe')

    def __init__(self, P, keys, tbl, state, used, keep, pe=False):
        self.P, self.keys, self.tbl, self.state, self.used, self.keep = P, keys, tbl, state, used, keep
        self.pe = pe  # end of a prompt: a client may resend the turn differently (e.g. without the reasoning)
        self.nbytes = sum(_nb(v) for v in state.values())


class KVPool:
    def __init__(self, n_tokens, dev, wid, edit='', cache_dir=CACHE_DIR, cap_gb=CACHE_GB, min_free_gb=MIN_FREE_GB,
                 io=None, pin_mb=PIN_MB):
        self.dev, self.io = torch.device(dev), io or HostIO()
        self.n = -(-n_tokens // PAGE) + 1                        # + the zero page (never allocated)
        self.lmaj = LAYOUT == 'layer'
        self.t = {k: torch.zeros(self.n, *page_shape(s, self.lmaj), dtype=dt, device=self.dev)
                  for k, (s, dt) in PAGE_LAYOUT.items()}
        self.ref, self.free = [0] * self.n, list(range(self.n - 1, 0, -1))
        self.on_pages = None  # sparse global attention (model.Cuda.summarize): [(page, valid slots)] written here
        self.wid, self.edit = wid, edit
        self.root = H(wid.encode(), b'\0', edit.encode(), b'\0', FORMAT.encode())
        self.nodes, self.pnode, self.evict, self.clock = {}, {}, {}, 0  # key -> Node; page -> Node; ref-1 Nodes
        self.parks = []
        self.restores = {'gpu': 0, 'disk': 0}  # (counters: restores from a GPU park / an SSD state; /metrics)
        self.dir, self.files, self.used_bytes = None, {}, 0      # path -> [size, last use] (every root)
        self.dpage, self.dext, self.states = {}, {}, {}          # page key -> (path, slot); path -> keys; P -> {k: path}
        self.pending, self.q, self.readers = {}, None, None      # path -> _Item (FIFO)
        self.pin_cap = pin_mb << 20
        self.rd, self.rdc = 0, threading.Condition()            # reads in progress (the writer pauses for them)
        if not cache_dir:
            return
        self.base, self.cap, self.min_free = cache_dir, int(cap_gb * 2 ** 30), int(min_free_gb * 2 ** 30)
        self.dir = os.path.join(cache_dir, self.root.hex())
        os.makedirs(self.dir, exist_ok=True)
        for d, _, fs in os.walk(cache_dir):
            for f in fs:
                p = os.path.join(d, f)
                if f.endswith('.tmp'):
                    os.remove(p)                                 # a write that crashed before its rename
                    continue
                if not f.endswith(('.ext', '.state')):
                    continue
                st = os.stat(p)
                self.files[p] = [st.st_size, st.st_mtime]
                self.used_bytes += st.st_size
                if d != self.dir:
                    continue
                if f.endswith('.state'):
                    P, k = f[:-6].split('-')
                    self.states.setdefault(int(P), {})[k] = p
                elif (m := _read_meta(p)) and self._meta_ok(m, 'ext') and m['pages'][-1] == f[:-4]:
                    self._index_ext(p, [bytes.fromhex(k) for k in m['pages']])
                else:
                    self._drop_file(p)

    # ------------------------------------------------------------------ pages
    def free_pages(self):
        return len(self.free)

    def can_admit(self, n_tokens, tbl=None):
        """Could reserve(tbl, n_tokens) succeed (free + evictable pages + pages only parks hold)?"""
        need = -(-n_tokens // PAGE) - (len(tbl.pages) if tbl else 0)
        c = collections.Counter(p for pk in self.parks for p in pk.tbl.pages)
        parked = sum(self.ref[p] == n + (p in self.pnode) for p, n in c.items())
        return need <= len(self.free) + len(self.evict) + parked

    def new_table(self):
        return Table(self)

    def fork(self, tbl, P):
        """New table for positions [0, P) of tbl: full pages shared (refcount), the partial last page copied into a
        private page. None if no page is free. Parks and park restores use it."""
        k = P // PAGE
        src = tbl.pages[:k + (P > k * PAGE)]
        for p in src:                                            # held first: the allocation may release tbl's park
            self._ref(p)
        ids = self._alloc(1) if P > k * PAGE else []
        if ids is None:
            for p in src:
                self._unref(p)
            return None
        if ids:
            for x in self.t.values():
                x[ids[0]] = x[src[k]]
            self._unref(src[k])
        new = self.new_table()
        self._push(new, src[:k] + ids)
        return new

    def _alloc(self, k):
        if len(self.free) < k:
            self._evict(k - len(self.free))
        while len(self.free) < k and self.parks:                 # parks give their pages back before a request waits
            self.release_parked(1)
            self._evict(min(k - len(self.free), len(self.evict)))
        if len(self.free) < k:
            return None
        ids = [self.free.pop() for _ in range(k)]
        for i in ids:
            self.ref[i] = 1
        return ids

    def _ref(self, p, d=1):
        """ref[p] += d, keeping the evictable set (cached pages only the cache holds) and the free list current."""
        self.ref[p] += d
        if (nd := self.pnode.get(p)) is not None:
            if self.ref[p] == 1:
                self.evict[nd.key] = nd
            else:
                self.evict.pop(nd.key, None)
        if self.ref[p] == 0:
            self.free.append(p)

    def _unref(self, p):
        self._ref(p, -1)

    def _add_node(self, nd):
        self.nodes[nd.key], self.pnode[nd.page] = nd, nd
        self._ref(nd.page, 0)

    def _drop_node(self, nd):
        del self.nodes[nd.key]
        del self.pnode[nd.page]
        self.evict.pop(nd.key, None)
        self._unref(nd.page)

    def _push(self, tbl, ids):
        a = len(tbl.pages)
        tbl.pages += ids
        if ids:
            tbl.t[a:a + len(ids)] = torch.tensor(ids, dtype=torch.long)

    def reserve(self, tbl, n_tokens):
        """Grow tbl to cover positions [0, n_tokens); evicts cached pages / parks if needed. False (nothing allocated)
        if the pool is short: the scheduler waits or preempts."""
        ids = self._alloc(max(0, -(-n_tokens // PAGE) - len(tbl.pages)))
        if ids is None:
            return False
        self._push(tbl, ids)
        return True

    def release(self, tbl):
        for p in tbl.pages:
            self._unref(p)
        tbl.pages = []
        tbl.t.zero_()

    def _evict(self, k):
        """Free k cached pages (LRU, deepest first); kept ones are written to SSD extents first (queued)."""
        out = heapq.nsmallest(k, self.evict.values(), key=lambda n: (n.used, -n.depth))
        if self.dir:
            self._spill([n for n in out if n.keep])
        for n in out:
            self._drop_node(n)

    def _spill(self, nodes):
        """Queue extent writes covering nodes: each with the resident ancestors before it in its 16-page group that are
        not on SSD yet (deepest first, so one run covers a group's spilled tail)."""
        runs, seen = [], set()
        for n in sorted(nodes, key=lambda n: -n.depth):
            if n.key in self.dpage or n.key in seen:
                continue
            run = [n]
            while run[0].depth % EXTENT and (p := self.nodes.get(run[0].pkey)) is not None \
                    and p.key not in self.dpage and p.key not in seen:
                run.insert(0, p)
            seen.update(x.key for x in run)
            runs.append(run)
        for i in range(0, len(runs), 4):                          # (<= 4 extents, ~61 MB, per host copy)
            self._save_many([self._extent_item(r) for r in runs[i:i + 4]])

    def _extent_item(self, run):
        ids = torch.tensor([n.page for n in run], device=self.dev)
        return (os.path.join(self.dir, run[-1].key.hex() + '.ext'), {'kind': 'ext', 'pages': [n.key.hex() for n in run]},
                {**{k: _u8(x).index_select(0, ids).view(x.dtype) for k, x in self.t.items()},
                 'keys': torch.stack([n.keys for n in run])})

    # ------------------------------------------------------------------ rows (reference access for tests/tools)
    def slot_rows(self, name, slots):
        """Token rows [n, G, NKV, b] (u8) of page tensor `name` at flat pool slots (page * PAGE + offset), any layout."""
        x = _u8(self.t[name])
        return x[slots // PAGE, :, slots % PAGE] if self.lmaj else x.view(-1, *x.shape[2:])[slots]

    def set_slot_rows(self, name, slots, rows):
        """slot_rows' inverse (rows u8 [n, G, NKV, b], or [n, NKV, b] with layer = the one global layer gi)."""
        x = _u8(self.t[name])
        if self.lmaj:
            x[slots // PAGE, :, slots % PAGE] = rows
        else:
            x.view(-1, *x.shape[2:])[slots] = rows

    def set_slot_layer(self, name, slots, gi, rows):
        """Write one global layer gi's rows [n, NKV, b] (u8) at flat slots."""
        x = _u8(self.t[name])
        if self.lmaj:
            x[slots // PAGE, gi, slots % PAGE] = rows
        else:
            x.view(-1, *x.shape[2:])[slots, gi] = rows

    def page_head(self, x, page, n):
        """The first n token rows of a page of device tensor x, as a view in the pool's layout."""
        return x[page, :, :n] if self.lmaj else x[page, :n]

    def put(self, tbl, name, p0, x):
        """Write token rows x [n, *row] of page tensor `name` at positions p0.. of tbl (p0 int, or int64 tensor [1])."""
        r = torch.arange(len(x), device=self.dev) + p0
        self.set_slot_rows(name, tbl.t[r // PAGE] * PAGE + r % PAGE, _u8(x))

    def get(self, tbl, name, a, b):
        r = torch.arange(a, b, device=self.dev)
        return self.slot_rows(name, tbl.t[r // PAGE] * PAGE + r % PAGE).view(self.t[name].dtype)

    # ------------------------------------------------------------------ prefix tree
    def chain(self, keys, k):
        """[key_0 .. key_k] for the first k full pages of keys (int64 cpu tensor, token_keys)."""
        out, b, w = [self.root], keys[:k * PAGE].numpy().tobytes(), PAGE * 8
        for i in range(k):
            out.append(H(out[-1], b[i * w:(i + 1) * w]))
        return out

    def publish(self, tbl, keys, n, keep=False):
        """Register tbl's full pages covering keys[:n] (written for every global layer). keep: worth an SSD copy when
        evicted (a continued chat). A page already cached under another page id stays private to tbl."""
        keys = _k(keys)
        k = n // PAGE
        chain = self.chain(keys, k)
        self.clock += 1
        for i in range(k):
            nd = self.nodes.get(chain[i + 1])
            if nd is None and tbl.pages[i] not in self.pnode:
                nd = Node(chain[i + 1], chain[i], keys[i * PAGE:(i + 1) * PAGE].clone(), i, tbl.pages[i])
                self.ref[nd.page] += 1
                self._add_node(nd)
            if nd is not None:
                nd.used, nd.keep = self.clock, nd.keep or keep

    def match(self, keys, k=None):
        """-> (new Table sharing the longest cached page prefix of keys (GPU, else read from SSD), tokens covered)."""
        keys = _k(keys)
        k = len(keys) // PAGE if k is None else k
        chain, plan = self.chain(keys, k), []
        self.clock += 1
        for i in range(k):
            blk, nd = keys[i * PAGE:(i + 1) * PAGE], self.nodes.get(chain[i + 1])
            if nd is not None:
                if not torch.equal(nd.keys, blk):
                    break
                self._ref(nd.page)                               # matched pages are never evicted by later loads
                plan.append(nd)
            elif chain[i + 1] in self.dpage:
                self._touch(self.dpage[chain[i + 1]][0])         # (not the LRU victim of this load's own spills)
                plan.append((chain[i + 1], chain[i], blk, i))
            else:
                break
        disk = [x for x in plan if not isinstance(x, Node)]
        got = self._load_pages(disk) if disk else {}
        ids, ok = [], True
        for x in plan:
            nd = x if isinstance(x, Node) else got.get(x[0])
            if ok and nd is not None:
                if not isinstance(x, Node):
                    self._ref(nd.page)
                nd.used = self.clock
                ids.append(nd.page)
            else:                                                # the prefix ends at the first page not loaded
                ok = False
                if isinstance(x, Node):
                    self._unref(x.page)
        tbl = self.new_table()
        self._push(tbl, ids)
        return tbl, len(ids) * PAGE

    def _load_pages(self, items):
        """SSD pages [(key, parent key, keys block, depth)] into the pool: one allocation (as many as fit), extents read
        by 4 threads into host buffers, copied in by HostIO. -> {key: Node} loaded (cache ref only). A missing,
        corrupt or mismatching file is deleted; a host allocation failure keeps it."""
        ids = self._alloc(min(len(items), len(self.free) + len(self.evict))) or []
        by_path = {}
        for it, pid in zip(items, ids):
            path, slot = self.dpage.get(it[0], (None, 0))       # (the allocation's spills may have dropped a file)
            by_path.setdefault(path, []).append((slot, it, pid))
        got, paths, bad = {}, [p for p in by_path if p is not None], []
        for _, _, pid in by_path.pop(None, []):
            self._unref(pid)
        with self._reading():                                    # (no writer waits in here: the writer pauses for it)
            for j in range(0, len(paths), 4):                    # (<= 4 extents of host staging in flight)
                reads = [(p, self._read_async(p)) for p in paths[j:j + 4]]
                for p, rd in reads:
                    r = rd()
                    for slot, (key, pkey, blk, depth), pid in by_path[p]:
                        if r is None or not self._page_ok(r, slot, key, blk):
                            self._unref(pid)
                            continue
                        for k, x in self.t.items():
                            self.io.to_device(_u8(x[pid]), _u8(r[1][k][slot]))
                        nd = got[key] = Node(key, pkey, blk.clone(), depth, pid)  # the alloc ref is the cache's
                        nd.keep = True
                        self._add_node(nd)
                    if r is not None:
                        self._touch(p)
                    elif rd.bad:
                        bad.append(p)
        for p in bad:
            self._drop_file(p)
        if self.on_pages is not None and got:  # sparse global attention: summaries of the loaded (full) pages
            self.on_pages([(nd.page, PAGE) for nd in got.values()])
        return got

    def _page_ok(self, r, slot, key, blk):
        m, t = r
        n = len(m.get('pages', ()))
        return self._meta_ok(m, 'ext') and slot < n and m['pages'][slot] == key.hex() \
            and all(t.get(k) is not None and tuple(t[k].shape) == (n, *page_shape(s, self.lmaj)) and t[k].dtype == dt
                    for k, (s, dt) in PAGE_LAYOUT.items()) \
            and tuple(t['keys'].shape) == (n, PAGE) and torch.equal(t['keys'][slot], blk)

    def _read_async(self, path):
        """Start reading path -> rd(): (meta, host tensors) or None; rd.bad = the file is bad (delete it). A file still
        queued for writing comes from its host copy (no wait behind the writer)."""
        def done(v, bad=False):
            f = lambda: v  # noqa: E731
            f.bad = bad
            return f
        if (m := self._mem(path)) is not None:
            return done(m)
        try:
            buf = self.io.empty(os.path.getsize(path))
        except OSError:
            return done(None, True)
        except RuntimeError as e:                                # host allocation failure: keep the file
            print(f'cache read skipped (file kept): {e}'[:200], flush=True)
            return done(None)
        if self.readers is None:
            self.readers = queue.Queue()
            for i in range(4):
                threading.Thread(target=_reader_loop, args=(self.readers,), name=f'mgread{i}', daemon=True).start()
        it = _Read(path, buf)
        self.readers.put(it)

        def rd():
            it.done.wait()
            rd.bad = it.r is None
            return it.r
        rd.bad = False
        return rd

    # ------------------------------------------------------------------ parks (GPU)
    def park(self, tbl, keys, state, keep=False, pe=False):
        """Park a state at P = len(keys) on the GPU (end of prompt >= SNAP_MIN, end of reply): its full pages are
        published (keep), the partial page forked. The pool owns `state` (device tensors, check_state) from here.
        -> the Park, or None if no page is free for the partial page."""
        keys = _k(keys)
        P = len(keys)
        assert (e := check_state(state, P)) is None, e
        self.publish(tbl, keys, P, keep)
        if keep:
            self._spill_prefix(keys, P // PAGE)
        for pk in [pk for pk in self.parks if pk.P == P and torch.equal(pk.keys, keys)]:
            self._drop_park(pk)
        snap = self.fork(tbl, P)
        if snap is None:
            return None
        self.clock += 1
        pk = Park(P, keys.clone(), snap, state, self.clock, keep, pe)
        self.parks.append(pk)
        return pk

    def release_parked(self, nbytes=None):
        """VRAM pressure (lesson 4): release parks, least recently used first, until nbytes of state are freed (None:
        all). A park another park extends (same chat, newer) is dropped, unless it ends a prompt (the client may resend
        the reply differently, e.g. without its reasoning, so only this state still matches); else a kept one goes to
        SSD first (without its logits). -> bytes freed."""
        freed = 0
        for pk in sorted(self.parks, key=lambda pk: pk.used):
            if nbytes is not None and freed >= nbytes:
                break
            dominated = any(o.P > pk.P and torch.equal(o.keys[:pk.P], pk.keys) for o in self.parks)
            if pk.keep and (pk.pe or not dominated) and self.dir:
                self.save_state(pk.tbl, pk.keys, pk.state)
            self._drop_park(pk)
            freed += pk.nbytes
        return freed

    def _drop_park(self, pk):
        self.parks.remove(pk)
        self.release(pk.tbl)

    def parked_bytes(self):
        return sum(pk.nbytes for pk in self.parks)

    # ------------------------------------------------------------------ states (restore points)
    def _state_key(self, keys, P, chain):
        return H(chain[P // PAGE], keys[P // PAGE * PAGE:P].numpy().tobytes(), str(P).encode()).hex()

    def save_state(self, tbl, keys, state):
        """SSD window snapshot at P = len(keys): state (check_state; any device; 'logits' is not saved) + tbl's rows of
        the partial last page; the full pages are published keep=True and queued for SSD too (window C fix). Queued for
        the writer (the host copy is taken now: the caller may reuse the tensors and pages at once). -> saved or queued
        (False: no room, or no cache dir)."""
        keys = _k(keys)
        if not self.dir:
            return False
        P = len(keys)
        assert (e := check_state(state, P)) is None, e
        self.publish(tbl, keys, P, keep=True)
        self._spill_prefix(keys, P // PAGE)
        k = self._state_key(keys, P, self.chain(keys, P // PAGE))
        path = os.path.join(self.dir, f'{P}-{k}.state')
        if path in self.files:
            self._touch(path)
            return True
        a, t = P // PAGE * PAGE, {}
        if P > a:
            t = {'p.' + n: self.page_head(x, tbl.pages[P // PAGE], P - a) for n, x in self.t.items()}
        t.update({'x.' + n: v for n, v in state.items() if n != 'logits'})
        if not self._save_many([(path, {'kind': 'state', 'key': k, 'P': P}, t)]):
            return False
        self.states.setdefault(P, {})[k] = path
        return True

    def restore_point(self, keys, upto=None):
        """Deepest usable restore point S <= upto (default len(keys)) -> (S, Park | state path | None). Index only.
        Usable: a parked or SSD state (a window snapshot: the sliding layers' last min(S, 2048) positions can't be
        rebuilt from pages) whose keys prefix `keys`, and, for SSD, whose full pages [0, S) are on the GPU or SSD."""
        keys = _k(keys)
        upto = len(keys) if upto is None else min(upto, len(keys))
        best = max((pk for pk in self.parks if pk.P <= upto and torch.equal(keys[:pk.P], pk.keys)),
                   key=lambda pk: pk.P, default=None)
        S0 = best.P if best else 0
        if self.dir:
            Ps = sorted((P for P, ks in self.states.items() if ks and S0 < P <= upto), reverse=True)
            chain = self.chain(keys, Ps[0] // PAGE) if Ps else None
            for P in Ps:
                path = self.states[P].get(self._state_key(keys, P, chain))
                if path and all(chain[i] in self.nodes or chain[i] in self.dpage for i in range(1, P // PAGE + 1)):
                    return P, path
        return (S0, best) if best else (0, None)

    def restore(self, keys, upto=None):
        """-> (tbl, S, state) for the deepest usable restore point (restore_point): tbl covers [0, S) (shared pages + a
        private page with the partial rows); state: device tensors, read-only (a park's own: the engine copies them into
        its rings). The caller reserve()s prompt + max_tokens and prefills keys[S:]. Else (None, 0, None)."""
        keys = _k(keys)
        upto = len(keys) if upto is None else upto
        while True:
            S, src = self.restore_point(keys, upto)
            if src is None:
                return None, 0, None
            if isinstance(src, Park):
                self.clock += 1
                src.used = self.clock
                tbl = self.fork(src.tbl, S)
                self.restores['gpu'] += tbl is not None
                return (tbl, S, src.state) if tbl is not None else (None, 0, None)
            tbl, n = self.match(keys, S // PAGE)
            if n == S // PAGE * PAGE and self.reserve(tbl, S) and (r := self._read_state(src, S)) is not None:
                if S > n:
                    for name, x in self.t.items():
                        self.io.to_device(_u8(self.page_head(x, tbl.pages[-1], S - n)), _u8(r['p.' + name]))
                self.restores['disk'] += 1
                return tbl, S, {name[2:]: self._dev(v) for name, v in r.items() if name.startswith('x.')}
            self.release(tbl)
            upto = S - 1

    def _dev(self, v):
        out = torch.empty(v.shape, dtype=v.dtype, device=self.dev)
        self.io.to_device(_u8(out), _u8(v))
        return out

    def _head_shape(self, name, n):  # (page_head's shape)
        s = PAGE_LAYOUT[name][0]
        return (s[0], n, *s[1:]) if self.lmaj else (n, *s)

    def _read_state(self, path, P):
        """State file at P -> host tensors, or None (a bad file is deleted)."""
        with self._reading():
            rd = self._read_async(path)
            r = rd()
        k = os.path.basename(path)[:-6].split('-')[1]
        if r is not None:
            m, t = r
            a, part = P // PAGE * PAGE, {n[2:]: v for n, v in t.items() if n.startswith('p.')}
            if self._meta_ok(m, 'state') and m.get('key') == k and m.get('P') == P \
                    and check_state({n[2:]: v for n, v in t.items() if n.startswith('x.')}, P) is None \
                    and set(part) == (set(PAGE_LAYOUT) if P > a else set()) \
                    and all(tuple(v.shape) == self._head_shape(n, P - a) for n, v in part.items()):
                self._touch(path)
                return t
            rd.bad = True
        if rd.bad:
            self._drop_file(path)
        return None

    def deepest(self, keys, upto):
        """Deepest P <= upto with a saved SSD state (written or queued) whose keys prefix keys, else 0. Index only."""
        keys = _k(keys)
        Ps = sorted((P for P, ks in self.states.items() if ks and P <= upto), reverse=True) if self.dir else []
        chain = self.chain(keys, Ps[0] // PAGE) if Ps else None
        return next((P for P in Ps if self._state_key(keys, P, chain) in self.states[P]), 0)

    def persist(self, tbl, keys, n):
        """Write tbl's full pages for keys[:n] to SSD now (published keep; skips pages already there; waits)."""
        keys = _k(keys)
        self.publish(tbl, keys, n, keep=True)
        self._spill_prefix(keys, n // PAGE)
        self.flush()

    def _spill_prefix(self, keys, k):
        """Queue extent writes for the first k published pages of keys not on SSD yet (window C fix: a state on SSD is
        useless after a restart without its pages, so kept pages are written with every SSD state and kept park, not
        only on eviction)."""
        if not self.dir or not k:
            return
        chain = self.chain(keys, k)
        self._spill([nd for i in range(k) if (i % EXTENT == EXTENT - 1 or i == k - 1)
                     and (nd := self.nodes.get(chain[i + 1])) is not None])

    # ------------------------------------------------------------------ disk
    def _meta_ok(self, meta, kind):
        return meta.get('kind') == kind and meta.get('weights') == self.wid and meta.get('edit') == self.edit \
            and meta.get('format') == FORMAT

    def _index_ext(self, path, keys):
        self.dext[path] = keys
        for i, k in enumerate(keys):
            self.dpage[k] = (path, i)

    @contextmanager
    def _reading(self):
        with self.rdc:
            self.rd += 1
        try:
            yield
        finally:
            with self.rdc:
                self.rd -= 1
                self.rdc.notify_all()

    def _pause(self):
        with self.rdc:  # (bounded: never hang the writer on a stuck reader)
            self.rdc.wait_for(lambda: not self.rd, timeout=2.0)

    def _mem(self, path):
        """A write still queued for path: (meta, host tensors) from its host copy (waits for the device -> host copy
        only), else None."""
        it = self.pending.get(path)
        if it is None:
            return None
        self._pump(until=it)
        return it.meta, it.tensors

    def _pump(self, until=None):
        """Hand queued writes whose host copy has landed to the writer thread, in order (main thread: ready() is the
        only CUDA call of the write path). until: block on ready() up to and including that item."""
        block = until is not None
        for it in list(self.pending.values()):
            if not it.queued:
                if it.ready is not None and not it.ready(block):
                    break
                it.ready, it.queued = None, True
                if self.q is None:
                    self.q = queue.Queue()
                    threading.Thread(target=_writer_loop, args=(self.q, self._pause), name='mgwrite',
                                     daemon=True).start()
                self.q.put(it)
            if it is until:
                break

    def _settle(self, path):
        """Wait for path's background write, if any; a failed write is dropped from the index. -> the file is usable."""
        it = self.pending.get(path)
        if it is None:
            return path in self.files
        self._pump(until=it)
        it.done.wait()
        del self.pending[path]                                   # (the host copy is freed here, on the main thread)
        if not it.ok:
            self._drop_file(path)
            return False
        if path in self.files:                                   # estimated size -> real size
            n = os.path.getsize(path)
            self.used_bytes += n - self.files[path][0]
            self.files[path][0] = n
        return True

    def poll(self):
        """Engine step hook: hand landed copies to the writer, settle finished writes."""
        self._pump()
        for p in [p for p, it in self.pending.items() if it.done.is_set()]:
            self._settle(p)

    def flush(self):
        """Wait for every queued write (tests, shutdown)."""
        for p in list(self.pending):
            self._settle(p)

    def close(self):
        """Shutdown: kept parks go to SSD (release_parked), every queued write lands, threads stop. Main thread."""
        if self.dir:
            self.release_parked()
        self.flush()
        if self.q is not None:
            self.q.put(None)
            self.q = None
        if self.readers is not None:
            for _ in range(4):
                self.readers.put(None)
            self.readers = None

    def _room(self, size):
        """Make room for size bytes: delete cache files (LRU, every root) until it fits under the cap and above the
        free-space floor. Deletes nothing (and returns False) if it would not fit even then."""
        self.poll()
        free = shutil.disk_usage(self.base).free - sum(self.files[p][0] for p in self.pending if p in self.files)
        cand = sorted((p for p in self.files if p not in self.pending), key=lambda p: self.files[p][1])
        gain = sum(self.files[p][0] for p in cand)
        if size > self.cap or free + gain - size < self.min_free or self.used_bytes - gain + size > self.cap:
            return False
        for p in cand:
            if self.used_bytes + size <= self.cap and free - size >= self.min_free:
                break
            free += self.files[p][0]
            self._drop_file(p)
        return True

    def _save_many(self, items):
        """Queue files [(path, meta, tensors)]: room for all of them (LRU), index entries now, one host copy for all.
        -> paths queued ([] if there's no room: nothing written, nothing deleted)."""
        total = sum(_size(t) for _, _, t in items)
        if not items or not self._room(total):
            return []
        while self.pending and self._inflight() + total > self.pin_cap:
            self._settle(next(iter(self.pending)))               # oldest write first (one FIFO writer)
        try:
            host, ready = self.io.to_host({(i, n): v for i, (_, _, t) in enumerate(items) for n, v in t.items()})
        except RuntimeError as e:                                # (host allocation / device failure): skipped
            print(f'cache write skipped: {type(e).__name__}: {e}'[:200], flush=True)
            return []
        for i, (path, meta, t) in enumerate(items):
            self.files[path] = [_size(t), time.time()]
            self.used_bytes += _size(t)
            meta = dict(meta, format=FORMAT, weights=self.wid, edit=self.edit)
            self.pending[path] = _Item(path, meta, {n: host[i, n] for n in t}, ready)
            if meta['kind'] == 'ext':
                self._index_ext(path, [bytes.fromhex(k) for k in meta['pages']])
        self._pump()
        return [p for p, _, _ in items]

    def _inflight(self):
        return sum(self.files[p][0] for p in self.pending if p in self.files)

    def _touch(self, path):
        if path in self.files:
            self.files[path][1] = time.time()
        try:
            os.utime(path)                                       # LRU order survives restarts
        except OSError:
            pass

    def _drop_file(self, path):
        if path in self.pending:
            self._settle(path)                                   # (a failed write has dropped it already)
        try:
            os.remove(path)
        except OSError:
            pass
        if path in self.files:
            self.used_bytes -= self.files.pop(path)[0]
        for k in self.dext.pop(path, ()):
            if self.dpage.get(k, (None,))[0] == path:
                del self.dpage[k]
        f = os.path.basename(path)
        if os.path.dirname(path) == self.dir and f.endswith('.state'):
            P, k = f[:-6].split('-')
            self.states.get(int(P), {}).pop(k, None)
