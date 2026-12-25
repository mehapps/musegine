"""Sparse global attention at long context (ARCHITECTURE §6 "sparse global attention"): the host side.

The 13 global layers are NoPE, so a key's position only enters the causal mask. Attending to a subset of whole
256-token pages is therefore the dense kernel run over a *virtual* page table that lists only the kept pages, with
every query row's position shifted down by the dropped tokens: same kernels (coop3 decode, verify, fp8 ping-pong
prefill + kv8 fill + key split), no kernel change. A selection unit (a decode row, or a QB-row block of a prefill
chunk) keeps, in this order: the first SINK pages, the top-K candidate pages by a Quest bound, then every page from
`rstart` to the unit's last page (the recent window, which holds every key a decode row's tree remap or a prefill
row's own chunk can reach). Candidates are the full pages between the sinks and rstart; their per-page key
summaries (min / max per kv head and dim, written when a page fills) are final.

Budget = a fixed page count (MG_SPARSE_PAGES): every key count is known on the host, which the prefill kernel's
scratch table (kvs) and the graphs' fixed launches need. With K >= the candidates (or below MG_SPARSE_FROM keys)
a row keeps its real page table and position: bit-identical to dense. MG_SPARSE_FORCE=1 sends such rows through
the selection anyway (all candidates kept, an identity virtual table: the matrix's full-budget == dense check).

Knobs, read per step (a captured graph reads them from the meta buffer): MG_SPARSE (0 off; the CUDA backend also
needs it at load to allocate the summaries and capture the sparse graphs), MG_SPARSE_FROM (keys, default 65,536),
MG_SPARSE_PAGES (K, default 256), MG_SPARSE_SINK (pages, 1), MG_SPARSE_RECENT (tokens, 2,048), MG_SPARSE_QB
(prefill rows per unit, a multiple of 8, default 128), MG_SPARSE_FORCE.
Selection variants (sparse r2): MG_SPARSE_FRAC (K = max(MG_SPARSE_PAGES, ceil(FRAC x candidates)), default 0),
MG_SPARSE_SCORE (0 = Quest's bound sum_d max(q min, q max); 1 = the page's box centre sum_d q (min + max) / 2),
MG_SPARSE_SUB (rows per pooled query inside a prefill unit, default 0 = the whole unit; at most SUBMAX a unit: a
page counts if it is near its best page for any (sub-query, head)).
Sparse r3: MG_SPARSE_HEADS=1 gives each kv head its own K pages (by its own 16 q heads' scores): the unit's two
virtual table rows sit side by side and its rows carry row slot ~row (index.h tbl_row), which the attention kernels
read per kv head; same key counts, so the virtual positions are shared.
"""
import os
from dataclasses import dataclass

PAGE = 256
SD = 15  # int32 fields of a unit descriptor (csrc/sparse.cuh SD_*)
(SD_ROW0, SD_NROWS, SD_TROW, SD_NS, SD_NC, SD_K, SD_RS, SD_RE, SD_OUT, SD_SOFF, SD_T0, SD_QV, SD_SUB,
 SD_SCORE, SD_HEADS) = range(SD)
SUBMAX = 8  # pooled queries a unit (csrc/sparse.cuh SP_SUBMAX)
PT = 32  # candidate pages per score tile (csrc/sparse.cuh SP_PT: 8 warps, 4 candidates each)


@dataclass(frozen=True)
class Cfg:
    on: bool
    frm: int
    pages: int
    sink: int
    recent: int
    qb: int
    force: bool
    frac: float = 0.0
    score: int = 0
    sub: int = 0
    heads: bool = False


def cfg():
    e = os.environ.get
    c = Cfg(on=e('MG_SPARSE', '0') not in ('', '0'), frm=int(e('MG_SPARSE_FROM') or 65536),
            pages=int(e('MG_SPARSE_PAGES') or 256), sink=int(e('MG_SPARSE_SINK') or 1),
            recent=int(e('MG_SPARSE_RECENT') or 2048), qb=int(e('MG_SPARSE_QB') or 128),
            force=e('MG_SPARSE_FORCE', '0') not in ('', '0'), frac=float(e('MG_SPARSE_FRAC') or 0),
            score=int(e('MG_SPARSE_SCORE') or 0), sub=int(e('MG_SPARSE_SUB') or 0),
            heads=e('MG_SPARSE_HEADS', '0') not in ('', '0'))
    assert c.pages >= 1 and c.sink >= 0 and c.recent >= 64 and c.qb >= 8 and c.qb % 8 == 0 and 0 <= c.frac <= 1 \
        and c.score in (0, 1) and c.sub >= 0, \
        f'MG_SPARSE_*: pages >= 1, sink >= 0, recent >= 64 (verify trees), qb a multiple of 8, frac in [0, 1], ' \
        f'score 0 / 1, sub >= 0: {c}'
    return c


@dataclass(frozen=True)
class Plan:
    ns: int      # sink pages (table entries [0, ns))
    nc: int      # candidate pages (entries [ns, ns + nc))
    k: int       # kept candidates
    rs: int      # first recent page (entry index)
    re: int      # last page the unit's rows may read + 1
    D: int       # dropped tokens: virtual position = position - D

    @property
    def vlen(self):
        return self.ns + self.k + self.re - self.rs


def plan(a, b, c, kmax, cf):
    """Unit of query rows at positions [a, b] whose own chunk starts at c (prefill: the eager group's first position,
    whose pages get their summaries at the end of this step; decode rows: c = a) and whose rows read keys up to kmax
    (a verify tree's rows sit at pos0 + row, beyond a row's own position). -> Plan, or None (dense: real table)."""
    rs = min(max(a - cf.recent, 0) // PAGE, c // PAGE)
    ns = min(cf.sink, rs)
    nc = rs - ns
    if not cf.on or b + 1 < cf.frm or nc <= 0 or (nc <= max(cf.pages, cf.frac * nc) and not cf.force):
        return None
    k = min(nc, max(cf.pages, -int(-cf.frac * nc // 1)))
    return Plan(ns, nc, k, rs, kmax // PAGE + 1, (nc - k) * PAGE)


def sub_rows(n, cf):
    """Rows per pooled query of an n-row unit: MG_SPARSE_SUB (0: all n), at least ceil(n / SUBMAX)."""
    return n if not cf.sub else max(cf.sub, -(-n // SUBMAX))


def eager_units(pos0, n, qb):
    """Row ranges [r0, r1) of a prefill group (positions pos0 ..) cut at absolute multiples of qb."""
    out, a = [], pos0
    while a < pos0 + n:
        b = min(pos0 + n, (a // qb + 1) * qb)
        out.append((a - pos0, b - pos0))
        a = b
    return out


def vtable(pages, p, idx):
    """Virtual page list: sinks, the kept candidates (idx: ascending candidate indices), the recent pages (per kv
    head under MG_SPARSE_HEADS: idx of that head)."""
    return list(pages[:p.ns]) + [pages[p.ns + int(i)] for i in idx] + list(pages[p.rs:p.re])


def key_index(p, idx, last):
    """Real key positions of a unit's virtual keys [0, last - D] (torch path gather), as a list of ranges."""
    out = [(0, p.ns * PAGE)] + [((p.ns + int(i)) * PAGE, (p.ns + int(i) + 1) * PAGE) for i in idx]
    return out + [(p.rs * PAGE, last + 1)]


def touched(p0, n):
    """(page index, valid slots) of every page holding positions [p0, p0 + n): the per-step summary list."""
    return [(pg, min(PAGE, p0 + n - pg * PAGE)) for pg in range(p0 // PAGE, (p0 + n - 1) // PAGE + 1)]
