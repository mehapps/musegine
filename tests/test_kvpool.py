"""CPU checks for kvpool.py: payload sizes (§5), media keys, page round trip, refcounts, eviction order, SSD extents
byte-exact (whole and partly used), restore points (deepest usable, window rows, missing pages), parks (dominated /
kept / one-off, pool pressure), checksum and crash handling, cap and free-space floor, key isolation (weights, edit,
FORMAT, planted files), the writer thread (queued restores, reads first, ready() gating, host buffers freed on the
main thread, no CUDA calls), the snapshot rule with cache_control hints. Every cache dir is a pytest tmp dir.
Ideas and cases ported from qwengine's tests/test_kvpool.py; re-derived for this payload."""
import gc
import inspect
import os
import random
import threading
import time
import weakref

import numpy as np
import pytest
import torch

import kvpool
from kvpool import EXTENT, KV_BYTES, PAGE, PAGE_LAYOUT, STATE_LAYOUT, VOCAB, W, KVPool

torch.manual_seed(0)


def pool(d, pages=8, wid='w-A', **kw):
    kw.setdefault('min_free_gb', 0)
    return KVPool(pages * PAGE, 'cpu', wid, cache_dir=d, **kw)


def rnd(shape, dt):
    """Random bytes of dtype dt (compared as bytes: random bf16 bits include NaNs)."""
    n = torch.Size(shape).numel() * dt.itemsize
    return torch.randint(0, 256, (n,), dtype=torch.uint8).view(dt).view(shape)


def b(x):
    return x.contiguous().view(torch.uint8)


def eq(x, y):
    return x.shape == y.shape and torch.equal(b(x), b(y))


def kv(n):
    return {k: rnd((n, *s), dt) for k, (s, dt) in PAGE_LAYOUT.items()}


def fill(p, tbl, data, p0=0):
    for k, x in data.items():
        p.put(tbl, k, p0, x)


def same(p, tbl, data, a, b_):
    return all(eq(p.get(tbl, k, a, b_), x[a:b_]) for k, x in data.items())


def state(P, dwin=False, logits=False):
    r = min(P, W)
    s = {'win': rnd((r, *STATE_LAYOUT['win'][0]), torch.bfloat16)}
    if dwin:
        s['dwin'] = rnd((r, *STATE_LAYOUT['dwin'][0]), torch.bfloat16)
    if logits:
        s['logits'] = torch.randn(VOCAB)
    return s


def seq(p, keys, data=None):
    """A table holding keys' K/V (random unless given) -> (tbl, data)."""
    t = p.new_table()
    assert p.reserve(t, len(keys))
    data = kv(len(keys)) if data is None else data
    fill(p, t, data)
    return t, data


def files(p, ext):
    return sorted(f for f in os.listdir(p.dir) if f.endswith(ext))


def test_layout_sizes(tmp_path):
    """§4/§5 payload: 3,744 B per token (13 layers x 2 heads x (64 B codes + 8 B scales) x K/V), 958,464 B per page;
    window 2,048 x 39 x 1,024 B = 81.8 MB, drafter window 41.9 MB, logits 0.8 MB. On disk: a 16-page extent is the
    pages + 8 B of token keys per token + header; a state is its window(s) + the partial page's rows."""
    assert KV_BYTES == 3744 and PAGE * KV_BYTES == 958_464
    row = {k: torch.Size(s).numel() * dt.itemsize for k, (s, dt) in STATE_LAYOUT.items()}
    assert W * row['win'] == 81_788_928 and W * row['dwin'] == 41_943_040 and VOCAB * 4 == 808_192
    p = pool(tmp_path, pages=20)
    keys = torch.arange(EXTENT * PAGE + 100)
    t, _ = seq(p, keys)
    p.persist(t, keys, len(keys))
    ext = [os.path.getsize(os.path.join(p.dir, f)) for f in files(p, '.ext')]
    full = EXTENT * PAGE * (KV_BYTES + 8)
    assert len(ext) == 1 and full < ext[0] < full + 4096, ext      # 15,368,192 B + header
    P = 9 * PAGE + 37
    assert p.save_state(t, keys[:P], state(P, dwin=True, logits=True))
    p.flush()
    st = os.path.getsize(os.path.join(p.dir, files(p, '.state')[0]))
    want = W * (row['win'] + row['dwin']) + 37 * KV_BYTES          # logits are park-only
    assert want < st < want + 4096, (st, want)
    p.close()


def test_media_keys():
    """engine_api.cache_keys (lists, accepted as is): the same placeholder run from two images never matches in the
    tree, the same image does, a pad's key depends on its index."""
    from engine_api import Media, Prompt, cache_keys, media_hash

    def prompt(data):
        m = Media('image', data, media_hash(data), [(10, 190)], (1, 20, 38))
        return cache_keys(Prompt([1] * 10 + [200005] * 190 + [2] * (PAGE - 200), [m]))
    k1, k1b, k2 = prompt(b'img-A'), prompt(b'img-A'), prompt(b'img-B')
    assert k1 == k1b and k1[10:200] != k2[10:200] and len(set(k1[10:200])) == 190 and min(k1[10:200]) < 0
    p = KVPool(4 * PAGE, 'cpu', 'w', cache_dir=None)
    t, _ = seq(p, torch.tensor(k1))
    p.publish(t, k1, PAGE)
    assert p.match(k2)[1] == 0 and p.match(k1b)[1] == PAGE


def test_roundtrip_isolation():
    p = KVPool(8 * PAGE, 'cpu', 'w', cache_dir=None)
    t1, t2 = p.new_table(), p.new_table()
    assert p.reserve(t1, 600) and p.reserve(t2, 300) and not set(t1.pages) & set(t2.pages)
    d1, d2 = kv(600), kv(300)
    fill(p, t2, {k: x[:100] for k, x in d2.items()})
    fill(p, t1, d1)
    fill(p, t2, {k: x[100:] for k, x in d2.items()}, p0=100)
    for a, b_ in ((0, 600), (16, 300), (252, 260), (512, 600)):
        assert same(p, t1, d1, a, b_), (a, b_)
    assert same(p, t2, d2, 0, 300)
    x = rnd((1, *PAGE_LAYOUT['k'][0]), torch.uint8)
    p.put(t1, 'k', torch.tensor([599]), x)                     # decode write at a device position
    assert eq(p.get(t1, 'k', 599, 600), x) and same(p, t1, {k: v[:599] for k, v in d1.items()}, 0, 599)
    assert not p.get(t2, 'k', 512, 1024).any()                 # unused entries point at the zero page


def test_refcount_eviction():
    p = KVPool(8 * PAGE, 'cpu', 'w', cache_dir=None)
    keys = torch.arange(3 * PAGE + 10)
    a, data = seq(p, keys)
    p.publish(a, keys, len(keys))
    assert len(p.nodes) == 3 and [p.ref[x] for x in a.pages] == [2, 2, 2, 1]
    k2 = keys.clone()
    k2[2 * PAGE + 5] = 10 ** 6
    m, n = p.match(k2)
    assert n == 2 * PAGE and m.pages == a.pages[:2] and same(p, m, data, 0, n)
    free0 = p.free_pages()
    p.release(a)
    assert p.free_pages() == free0 + 1                         # only the private tail page came back
    assert p.can_admit(6 * PAGE) and not p.can_admit(7 * PAGE + 1)
    c = p.new_table()
    assert not p.reserve(c, 8 * PAGE) and c.pages == []        # too big: nothing allocated
    assert p.reserve(c, 6 * PAGE) and len(p.nodes) == 2         # evicts the unshared cached page 3
    p.release(m), p.release(c)
    assert p.reserve(c, 8 * PAGE) and not p.nodes


def test_eviction_order():
    """LRU first (by last publish/match), deepest first within a chain."""
    p = KVPool(6 * PAGE, 'cpu', 'w', cache_dir=None)
    old, new = torch.arange(2 * PAGE), torch.arange(2 * PAGE) + 10 ** 5
    for k in (old, new):
        t, _ = seq(p, k)
        p.publish(t, k, len(k))
        p.release(t)
    x = p.new_table()
    assert p.reserve(x, 3 * PAGE)                              # 2 free + 1 evicted: old's deepest page
    co, cn = p.chain(old, 2), p.chain(new, 2)
    assert co[1] in p.nodes and co[2] not in p.nodes and cn[2] in p.nodes
    p.match(old)                                               # old is now the most recent
    assert p.reserve(x, 4 * PAGE) and cn[2] not in p.nodes and co[1] in p.nodes


def test_extents_byte_exact(tmp_path):
    """20 kept pages evicted -> one 16-page extent + one 4-page extent; a fresh pool (restart) reads them back byte for
    byte; a prompt that diverges inside an extent uses its first pages only."""
    p = pool(tmp_path, pages=24)
    keys = torch.arange(1000, 1000 + 20 * PAGE + 50)
    t, data = seq(p, keys)
    p.publish(t, keys, len(keys), keep=True)
    p.release(t)
    x = p.new_table()
    assert p.reserve(x, 24 * PAGE)                             # evicts all 20 -> spilled
    p.release(x)
    p.close()
    assert len(files(p, '.ext')) == 2 and not p.nodes
    q = pool(tmp_path, pages=24)
    assert len(q.dpage) == 20
    m, n = q.match(keys)
    assert n == 20 * PAGE and same(q, m, data, 0, n)
    q.release(m)
    x = q.new_table()
    assert q.reserve(x, 24 * PAGE)
    q.release(x)
    edited = keys.clone()
    edited[10 * PAGE + 3] = -5
    m, n = q.match(edited)
    assert n == 10 * PAGE and same(q, m, data, 0, n)
    q.release(m)
    assert q.free_pages() + len(q.evict) == q.n - 1            # no page leaked
    q.close()


def test_restore_points(tmp_path):
    """Deepest usable restore point: a window snapshot (pages alone don't do: the sliding window can't be rebuilt), at or
    before the divergence, whose pages are all on the GPU or SSD; the partial page and the window come back exactly
    (window rows = min(P, 2048))."""
    p = pool(tmp_path, pages=24)
    keys = torch.arange(50, 50 + 20 * PAGE)
    t, data = seq(p, keys)
    P1, P2 = 300, 17 * PAGE + 10
    s1, s2 = state(P1), state(P2, dwin=True)
    assert p.save_state(t, keys[:P1], s1) and p.save_state(t, keys[:P2], s2)
    p.publish(t, keys, len(keys), keep=True)                   # pages deeper than any snapshot
    assert p.restore_point(keys) == (P2, p.states[P2][next(iter(p.states[P2]))])
    assert p.restore_point(keys, P2 - 1)[0] == P1
    assert p.restore_point(keys[:P1 - 1])[0] == 0              # no state is a prefix of it
    edited = keys.clone()
    edited[P2 - 5] += 1                                        # diverges just before P2
    assert p.restore_point(edited)[0] == P1
    tbl, S, st = p.restore(keys)
    assert S == P2 and same(p, tbl, data, 0, S) and set(st) == {'win', 'dwin'}
    assert st['win'].shape[0] == W and eq(st['win'], s2['win']) and eq(st['dwin'], s2['dwin'])
    assert not p.get(tbl, 'k', S, S + 5).any() and len(tbl.pages) == 18
    p.release(tbl)
    p.release(t)
    x = p.new_table()
    assert p.reserve(x, 24 * PAGE)                             # every page to SSD: 16-page extent + 1-page + ...
    p.release(x)
    p.flush()
    page16 = p.chain(keys, 17)[17]
    ext = p.dpage[page16][0]
    os.remove(ext)                                             # an extent deleted behind the index's back
    tbl, S, st = p.restore(keys)
    assert S == P1 and eq(st['win'], s1['win']) and st['win'].shape[0] == P1 and same(p, tbl, data, 0, P1)
    p.release(tbl)
    assert p.restore_point(keys)[0] == P1                      # the missing extent left the index
    p.close()


def test_parks(tmp_path):
    """A park restores from the GPU (its own tensors, pages shared); under VRAM pressure the LRU park goes first: one a
    newer park extends is dropped (no SSD write), a kept one is written without logits, a one-off one is dropped;
    parks give pool pages back before a request waits."""
    p = pool(tmp_path, pages=12)
    keys = torch.arange(7, 7 + 3 * PAGE + 40)
    t, data = seq(p, keys)
    A, B = 400, len(keys)
    sa, sb = state(A, logits=True), state(B, dwin=True, logits=True)
    pa, pb = p.park(t, keys[:A], sa, keep=True), p.park(t, keys, sb, keep=True)
    p.release(t)
    longer = torch.cat((keys, torch.tensor([1, 2, 3])))
    tbl, S, st = p.restore(longer)
    assert S == B and st is sb and same(p, tbl, data, 0, B) and tbl.pages[:3] == pb.tbl.pages[:3]
    assert p.restores == {'gpu': 1, 'disk': 0}                 # (/metrics counters)
    p.release(tbl)
    assert p.parked_bytes() == pa.nbytes + pb.nbytes
    assert p.release_parked(1) == pa.nbytes and p.parks == [pb] and not files(p, '.state')  # dominated: dropped
    one = torch.arange(90000, 90000 + 300)
    t2, _ = seq(p, one)
    p.park(t2, one, state(300, logits=True), keep=False)
    p.release(t2)
    p.release_parked()
    p.flush()
    assert not p.parks and len(files(p, '.state')) == 1        # kept B to SSD, the one-off dropped
    tbl, S, st = p.restore(longer)
    assert S == B and set(st) == {'win', 'dwin'} and eq(st['win'], sb['win']) and same(p, tbl, data, 0, B)
    assert p.restores == {'gpu': 1, 'disk': 1}
    p.release(tbl)
    # pool pressure: parks hold pages, can_admit counts them, reserve releases them
    q = KVPool(6 * PAGE, 'cpu', 'w', cache_dir=None)
    k = torch.arange(4 * PAGE + 9)
    t, _ = seq(q, k)
    q.park(t, k, state(len(k)), keep=True)
    q.release(t)
    assert q.free_pages() == 1 and q.can_admit(6 * PAGE)
    x = q.new_table()
    assert q.reserve(x, 6 * PAGE) and not q.parks
    p.close()


def test_checksum_and_crash(tmp_path):
    """A flipped byte (crc), a torn file and a leftover .tmp: the bad file is deleted when read, the restore falls back,
    the prefix ends there; startup deletes .tmp files."""
    p = pool(tmp_path, pages=20)
    keys = torch.arange(300, 300 + 18 * PAGE)
    t, data = seq(p, keys)
    P1, P2 = 2 * PAGE + 5, 17 * PAGE + 3
    assert p.save_state(t, keys[:P1], state(P1)) and p.save_state(t, keys[:P2], state(P2))
    p.persist(t, keys, len(keys))
    p.release(t)
    p.close()
    sp = os.path.join(p.dir, [f for f in files(p, '.state') if f.startswith(f'{P2}-')][0])
    with open(sp, 'r+b') as f:                                 # flip a byte in the deeper state
        f.seek(5000)
        c = f.read(1)
        f.seek(5000)
        f.write(bytes([c[0] ^ 1]))
    open(sp + '.123.tmp', 'wb').write(b'half a file')
    q = pool(tmp_path, pages=20)
    assert not os.path.exists(sp + '.123.tmp')
    tbl, S, _ = q.restore(keys)
    assert S == P1 and not os.path.exists(sp) and same(q, tbl, data, 0, P1)
    q.release(tbl)
    x = q.new_table()
    assert q.reserve(x, 20 * PAGE)
    q.release(x)
    e2 = q.dpage[q.chain(keys, 17)[17]][0]                     # torn second extent
    with open(e2, 'r+b') as f:
        f.truncate(os.path.getsize(e2) // 2)
    m, n = q.match(keys)
    assert n == 16 * PAGE and not os.path.exists(e2) and e2 not in q.files and same(q, m, data, 0, n)
    q.release(m)
    q.close()


def test_cap_and_floor(tmp_path):
    p1 = os.path.join(tmp_path, 'probe')
    p = pool(p1)
    k0 = torch.arange(PAGE)
    t, _ = seq(p, k0)
    p.persist(t, k0, PAGE)
    one = p.used_bytes                                         # one 1-page extent on disk
    d = os.path.join(tmp_path, 'c')
    p = pool(d, cap_gb=2.5 * one / 2 ** 30)
    for i in range(3):                                         # three 1-page extents, room for two
        k = torch.arange(PAGE)
        k[0] = -1 - i
        t, _ = seq(p, k)
        p.persist(t, k, PAGE)
        p.release(t)
        time.sleep(0.02)
    names = files(p, '.ext')
    first = p.chain(torch.cat((torch.tensor([-1]), torch.arange(1, PAGE))), 1)[1].hex() + '.ext'
    assert len(names) == 2 and first not in names and p.used_bytes <= p.cap
    g = pool(d, min_free_gb=1e9)                               # free-space floor: no writes, no deletes
    t, _ = seq(g, torch.arange(PAGE) + 7)
    g.persist(t, torch.arange(PAGE) + 7, PAGE)
    assert files(g, '.ext') == names and not g.save_state(t, torch.arange(5), state(5))
    h = pool(d, cap_gb=0.5 * one / 2 ** 30)                    # bigger than the cap: skipped, nothing deleted
    t, _ = seq(h, torch.arange(PAGE) + 9)
    h.persist(t, torch.arange(PAGE) + 9, PAGE)
    assert files(h, '.ext') == names
    p.close(), g.close(), h.close()


def test_key_isolation(tmp_path):
    """Weights id, edit id and FORMAT are in the key (lesson 1): other ones never hit; a file from other weights planted
    under the right name is rejected and deleted; the right pool still hits."""
    keys = torch.arange(11, 11 + PAGE + 20)
    p = pool(tmp_path, wid='w-A', edit='e1')
    t, _ = seq(p, keys)
    assert p.save_state(t, keys, state(len(keys)))
    p.persist(t, keys, len(keys))
    p.close()
    assert pool(tmp_path, wid='w-B', edit='e1').restore(keys) == (None, 0, None)
    assert pool(tmp_path, wid='w-A', edit='').restore(keys) == (None, 0, None)
    orig = kvpool.FORMAT
    kvpool.FORMAT = orig + '-x'
    try:
        assert pool(tmp_path, wid='w-A', edit='e1').restore(keys) == (None, 0, None)
    finally:
        kvpool.FORMAT = orig
    b = pool(tmp_path, wid='w-B', edit='e1')                   # plant A's files under B's names
    ext = os.path.join(b.dir, b.chain(keys, 1)[1].hex() + '.ext')
    st = os.path.join(b.dir, f'{len(keys)}-{b._state_key(keys, len(keys), b.chain(keys, 1))}.state')
    os.link(os.path.join(p.dir, files(p, '.ext')[0]), ext)
    os.link(os.path.join(p.dir, files(p, '.state')[0]), st)
    b = pool(tmp_path, wid='w-B', edit='e1')
    assert not os.path.exists(ext)                             # extent: rejected by its header at startup
    t, _ = seq(b, keys)
    b.publish(t, keys, len(keys))                              # (B's own pages, so the planted state gets read)
    assert b.restore_point(keys)[0] == len(keys)
    assert b.restore(keys) == (None, 0, None) and not os.path.exists(st)  # state: rejected by its header when read
    tbl, S, _ = pool(tmp_path, wid='w-A', edit='e1').restore(keys)
    assert S == len(keys)


class TrackIO(kvpool.HostIO):
    """Host buffers whose freeing thread is recorded; ready() stays False until released (or a blocking wait)."""

    def __init__(self):
        self.freed, self.live, self.gate = [], 0, threading.Event()
        self.gate.set()

    def empty(self, nbytes):
        a = np.empty(nbytes, np.uint8)
        self.live += 1
        weakref.finalize(a, lambda: self.freed.append(threading.current_thread().name))
        return torch.from_numpy(a)

    def to_host(self, tensors):
        out, _ = super().to_host(tensors)
        gate = self.gate
        return out, lambda block: (gate.set() if block else None) or gate.is_set()


def test_writer_thread(tmp_path, monkeypatch):
    """Held writer (blocked until released; no wall-clock timing, so CPU load can't fail it): a restore of a still-
    queued state and its spilled pages reads their host copies at once, == the data; with a read running the writer
    doesn't start a file's tensors; a copy whose ready() is False is not handed to the writer (poll), a blocking
    flush waits for it; every host buffer is freed on the main thread; the writer has no CUDA calls; after flush
    every file reads back."""
    real = kvpool._write
    hold = threading.Event()

    def slow(path, meta, tensors, pause=None):
        hold.wait()
        real(path, meta, tensors, pause)

    def patient(self):  # (the 2 s reader timeout, made long enough that a loaded CPU can't hit it here)
        with self.rdc:
            self.rdc.wait_for(lambda: not self.rd, timeout=120)
    monkeypatch.setattr(kvpool, '_write', slow)
    monkeypatch.setattr(kvpool.KVPool, '_pause', patient)
    io = TrackIO()
    p = pool(tmp_path, pages=10, io=io)
    others = []
    for i in range(3):                                         # queue other chats' snapshots first
        k = torch.arange(PAGE) + 10 ** 6 * (i + 1)
        t, _ = seq(p, k)
        assert p.save_state(t, k[:200], state(200))
        p.release(t)
        others.append(k[:200])
    keys = torch.arange(100, 100 + 2 * PAGE + 5)
    t, data = seq(p, keys)
    s = state(len(keys), dwin=True)
    assert p.save_state(t, keys, s)
    p.release(t)
    x = p.new_table()
    assert p.reserve(x, 10 * PAGE)                             # spills the target's 2 pages (queued)
    p.release(x)
    assert len(p.pending) >= 5 and not p.nodes
    tbl, P, st = p.restore(keys)                               # returns while every write is still held
    assert P == len(keys) and len(p.pending) >= 5 and not any(it.done.is_set() for it in p.pending.values())
    assert eq(st['win'], s['win']) and eq(st['dwin'], s['dwin']) and same(p, tbl, data, 0, P)
    p.release(tbl)
    hold.set()
    p.flush()
    k3 = torch.arange(20000, 20000 + 300)                      # reads first
    t, _ = seq(p, k3)
    with p._reading():
        assert p.save_state(t, k3, state(300))
        path = next(reversed(p.pending))
        time.sleep(0.8)
        assert not os.path.exists(path)
    p.flush()
    assert os.path.exists(path)
    p.persist(t, k3, len(k3))
    p.release(t)
    k4 = torch.arange(30000, 30000 + 300)
    t, _ = seq(p, k4)
    p.persist(t, k4, PAGE)
    io.gate.clear()                                            # device -> host copy not landed yet
    assert p.save_state(t, k4, state(300))
    path = next(reversed(p.pending))
    time.sleep(0.5)
    p.poll()
    assert not p.pending[path].queued and not os.path.exists(path)
    p.flush()                                                  # blocks on ready(): then written
    assert os.path.exists(path)
    p.release(t)
    p.close()
    gc.collect()
    assert io.freed and set(io.freed) == {'MainThread'}, set(io.freed)
    for fn in (kvpool._writer_loop, real):
        assert 'cuda' not in inspect.getsource(fn).split('"""')[-1], fn.__name__
    io2 = TrackIO()
    q = pool(tmp_path, pages=10, io=io2)                       # every queued file landed intact (read by the readers)
    for k in others + [keys, k3, k4]:
        tb, S, _ = q.restore(k)
        assert S == len(k), (S, len(k))
        q.release(tb)
    assert not [f for f in os.listdir(q.dir) if f.endswith('.tmp')]
    q.close()
    del tb, _
    gc.collect()
    assert len(io2.freed) == io2.live >= 6 and set(io2.freed) == {'MainThread'}, (io2.freed, io2.live)


def test_write_error(tmp_path, monkeypatch):
    """ENOSPC / EIO in the writer: no exception, no .tmp left, the file leaves the index."""
    p = pool(tmp_path)

    def full(path, meta, tensors, pause=None):
        open(f'{path}.{os.getpid()}.tmp', 'wb').write(b'partial')
        raise OSError(28, 'No space left on device (injected)')
    monkeypatch.setattr(kvpool, '_write', full)
    k = torch.arange(PAGE + 3)
    t, _ = seq(p, k)
    assert p.save_state(t, k, state(len(k)))
    p.persist(t, k, len(k))
    assert not os.listdir(p.dir) and not p.files and not p.dpage and p.restore(k) == (None, 0, None)
    p.close()


def snap_ref(P, L, B, last, S, hints=(), smin=0):
    """The rule restated token by token (inkgine test_api snap_ref) + hints."""
    out, inB = [], B is not None and P < B < L
    for p in range(P, L):
        if inB and p == B:
            fire = p - last >= S
        else:
            fire = (B - P >= S) if inB and p < B else (L - (B if inB and p > B else P) >= S)
            fire = fire and p - last >= S
        fire = fire or (p in hints and p > last and p >= smin)
        if fire:
            out.append(p)
            last = p
    return out


def test_snap_rule():
    """snap_next driven chunk by chunk as the engine drives it (chunks end on snapshot positions; last = p after each,
    also when the write was skipped) == the rule restated token by token, with and without cache_control hints."""
    rng = random.Random(0)
    for _ in range(4000):
        S = rng.choice([4, 16, 50])
        L = rng.randint(1, 400)
        P = rng.randint(0, L - 1)
        last = rng.randint(0, P)
        B = rng.choice([None, rng.randint(0, L)])
        hints = set(rng.sample(range(L + 2), rng.choice([0, 0, 1, 3]))) if L > 3 else set()
        smin = rng.choice([0, 30])
        chunk, a, got, ln = rng.choice([1, 7, 64, 1000]), P, [], last
        while a < L:
            ck = kvpool.snap_next(L, P, a, ln, B, S, hints, smin)
            if ck == a:
                got.append(a)
                ln = a
                ck = kvpool.snap_next(L, P, a, ln, B, S, hints, smin)
            a = min(L, a + chunk) if ck is None else min(a + chunk, ck)
        assert got == snap_ref(P, L, B, last, S, hints, smin), (L, P, last, B, S, hints, smin, chunk, got)


def test_weights_and_edit_id(tmp_path):
    md, dd = tmp_path / 'm', tmp_path / 'd'
    md.mkdir(), dd.mkdir()
    (md / 'model.safetensors').write_bytes(b'abc')
    (md / 'config.json').write_text('{}')
    (dd / 'model.safetensors').write_bytes(b'drafter')
    c = str(tmp_path / 'c')
    a = kvpool.weights_id([md, dd], c)
    assert kvpool.weights_id([md, dd], c) == a
    (dd / 'model.safetensors').write_bytes(b'drafter2')        # a drafter change is a cache change too
    b_ = kvpool.weights_id([md, dd], c)
    (md / 'config.json').write_text('{"x": 1}')
    assert len({a, b_, kvpool.weights_id([md, dd], c)}) == 3
    (md / 'edit.pt').write_bytes(b'E1')
    e1 = kvpool.edit_id(str(md / 'edit.pt'))
    (md / 'edit.pt').write_bytes(b'E2')
    assert kvpool.edit_id('') == '' and kvpool.edit_id(None) == '' and e1 != kvpool.edit_id(str(md / 'edit.pt'))


def test_bad_state_rejected():
    p = KVPool(4 * PAGE, 'cpu', 'w', cache_dir=None)
    assert kvpool.check_state(state(3000), 3000) is None and kvpool.check_state(state(100), 100) is None
    assert kvpool.check_state(state(100), 101) and kvpool.check_state({'dwin': state(5, dwin=True)['dwin']}, 5)
    t, _ = seq(p, torch.arange(10))
    with pytest.raises(AssertionError):
        p.park(t, torch.arange(10), state(9))
