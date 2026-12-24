"""tests/kemu.py's emulation of the decode megakernel ops (csrc/ops_mega.cu, mega.py): mega_rec_<op> keeps the call
(checked against its reg.cpp schema by Emu like any op) under its record index; mega_step runs the stored calls in the
order mega.simulate gives for the instruction table (the device protocol: per-CTA task order, counters, the chunk
ring, exclusive attention) through Emu's own op emulations, so an emulated step equals the graph step's op sequence
whenever the plan's dependencies are sound (tests/test_mega.py checks those separately)."""
import torch

import mega


def _rec(name):
    def store(self, rec, idx, *args):
        self._mega_calls.setdefault(rec.data_ptr(), {})[idx] = (name, 0, args)
    return store


def _rec_attention(self, rec, idx, part, *args):
    self._mega_calls.setdefault(rec.data_ptr(), {})[idx] = ('attention', part, args)


def _mega_step(self, tab, rec, rec_host, ws, n, nctas, zero_bytes, l2ahead, trace=None, prof=None, tasks=None):
    assert tab.shape[0] >= n and tab.shape[1] == mega.MF_NF and zero_bytes <= ws.numel() * 4 and 1 <= nctas and \
        l2ahead >= 0
    calls = self._mega_calls[rec_host.data_ptr()]
    assert all(i in calls for i in range(n)), 'mega_step: a record was never written'
    ws.view(-1)[:zero_bytes // 4].zero_()
    key = (rec_host.data_ptr(), n, nctas)
    if key not in self._mega_order:  # (the first n instructions: a window's bisection runs prefixes)
        self._mega_order[key] = mega.simulate(tab[:n], nctas, seed=n)
    for i in self._mega_order[key]:
        name, part, args = calls[i]
        if name == 'attention':
            if part == 0:  # (the emulated attention op is the body + the combine: its part 1 adds nothing)
                self._attention(*args)
        else:
            getattr(self, '_' + name)(*args)
    if trace is not None:  # (every CTA done with the last instruction)
        trace.view(-1, 4)[:nctas] = torch.tensor([n - 1, 3, 0, 0], dtype=torch.int32)
    self.mega_steps = getattr(self, 'mega_steps', 0) + 1


def install(Emu):
    Emu._mega_calls = None
    init = Emu.__init__

    def __init__(self, *a, **kw):
        init(self, *a, **kw)
        self._mega_calls, self._mega_order = {}, {}
    Emu.__init__ = __init__
    for op in ('gemm_w4a16', 'gemm_w4a4', 'qkvg_post', 'post_edit_residual', 'down_act_quant', 'head_norm_rope'):
        setattr(Emu, '_mega_rec_' + op, _rec(op))
    Emu._mega_rec_attention = _rec_attention
    Emu._mega_step = _mega_step
