"""tests/kemu.py's emulation of the scale4 ops (csrc/scale4_ops.cuh, ARCHITECTURE §7 "scale4"): scale4_check decodes
every record with kref.scale4_decode (what the decode kernels feed the MMA) and counts the scale bytes that differ
from the repacked scales; scale4_link / scale4_clear keep the registry (the decode GEMMs' bits do not depend on it, so
the emulated GEMMs ignore it). Emu.s4_links: {id(w): (rec, base, a4, K)} for the wiring tests."""
import torch

from tests import kref


def _n(ws, K):
    N = ws.numel() // (K // 16)
    assert K % 256 == 0 and N % 16 == 0 and ws.numel() == N * K // 16, 'scale4: ws [N, K/16], K % 256'
    return N


def _scale4_check(self, rec, base, ws, a4, K, bad):
    N = _n(ws, K)
    assert rec.numel() == N // 16 * (K // 64) * kref.S4_REC and base.numel() == N and bad.dtype == torch.int32, \
        'scale4_check: rec [N/16 * K/64 * 36], base [N], bad int32'
    P = kref.scale4_tiles(ws.view(torch.uint8).numpy(), N, K, bool(a4))
    D = kref.scale4_decode(rec.numpy().reshape(N // 16, K // 64, kref.S4_REC), base.numpy(), P, bool(a4))
    bad.view(-1)[0] += int((D != P).sum())


def _scale4_link(self, w, ws, rec, base, a4, K):
    N = _n(ws, K)
    if rec is None:
        self.s4_links.pop(w.data_ptr(), None)
        return
    assert base is not None and w.numel() == N * K // 2 and rec.numel() == N // 16 * (K // 64) * kref.S4_REC and \
        base.numel() == N, 'scale4_link: w [N, K/2], rec [N/16 * K/64 * 36], base [N]'
    self.s4_links[w.data_ptr()] = (rec, base, int(a4), int(K))


def _scale4_clear(self):
    self.s4_links.clear()


def install(Emu):
    init = Emu.__init__

    def __init__(self, *a, **k):
        init(self, *a, **k)
        self.s4_links = {}
    Emu.__init__ = __init__
    Emu._scale4_check, Emu._scale4_link, Emu._scale4_clear = _scale4_check, _scale4_link, _scale4_clear
