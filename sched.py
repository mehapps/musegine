"""Request scheduling on one worker thread: a priority queue, admission by pages, mixed prefill/decode steps.

Each iteration:
  - cancelled requests end (pages and slot freed, nothing parked);
  - admission (one prefill at a time): the head of the queue starts when a slot is free and the engine has room. A
    head that gets NoRoom blocks the queue (head of line: a big request isn't starved by a stream of small ones);
    alone for MG_NOROOM_S it fails. Priority only orders the queue: a VIP never pauses running prefill or decode
    (lesson 5). The one pause is short-first, within a priority level and only between chunks: a waiting request with
    an uncached suffix <= MG_SHORT_MAX parks a running prefill with > 4x that left, once that prefill has run a chunk
    since its (re)start;
  - one mixed step (ARCHITECTURE §3.7): the prefill's next chunk (eng.chunk rows alone, eng.mix_chunk while decodes
    ride along) plus a row group for every decoding request, in one forward. Every decoding request gets a row every
    step. Decode during prefill (ARCHITECTURE "scheduler: decode during prefill"): MG_MIX_MS is the target ms between
    decode steps while a prefill runs; when measured steps run behind it (long context: one attention wave of a
    mix_chunk costs more than the budget), the next step leaves the prefill out (a decode-only step, never two in a
    row). MG_MIX_MS_VIP: the budget while a decoding request outranks the prefill. MG_MIX_MS=0: the old policy (no
    decode-only steps; a suffix < MG_SHORT_MIX gets full chunks while decodes ride along).
The engine feeds sampled tokens to Request.feed; this thread ends requests that are done and reports errors.
Outbox carries the requests' events to the event loop: one loop wake per burst, held during a decode step until the
engine's next graph launch (Outbox.flush; a woken loop would take the GIL while the GPU waits on host prep)."""
import heapq
import itertools
import os
import threading
import time
import traceback
import weakref

from engine_api import BadRequest, NoRoom, OutOfMemory

NOROOM_S = float(os.environ.get('MG_NOROOM_S', 30))
SHORT_FIRST = os.environ.get('MG_SHORT_FIRST', '1') == '1'
SHORT_MAX = int(os.environ.get('MG_SHORT_MAX', 16384))
SHORT_MIX = int(os.environ.get('MG_SHORT_MIX', 8192))  # a suffix this short gets full chunks while decodes run
SLOW_S = float(os.environ.get('MG_SLOW_STEP_S', 0.5))   # a step this long is counted (and logged, first 100)
MIX_MS = float(os.environ.get('MG_MIX_MS', 100))       # decode during prefill: target ms a decode step (0: off)
MIX_MS_VIP = float(os.environ.get('MG_MIX_MS_VIP', 50))  # ... while a decoding request outranks the prefill
PRIORITY = os.environ.get('MG_PRIORITY', '1') == '1'    # 0: request priority ignored, arrival order (qwengine prod's
#                                                         QW_PRIORITY=0 since 2026-12-05; deploy/compose sets it)

M = dict(requests=0, preemptions=0, short_preemptions=0, prompt_tokens=0, cached_tokens=0, completion_tokens=0,
         steps=0, decode_rows=0, prefill_rows=0, decode_only_steps=0, step_s=0.0, slow_steps=0, errors=0, ooms=0,
         cancelled=0, last_ttft_s=0.0, last_queue_s=0.0)


class Outbox:
    """Scheduler thread -> event loop. put() queues; the first item of a burst schedules one drain on the loop. While
    `hold` is set (a decode step is in flight), wakes wait for flush() (the engine calls it after launching the next
    step) or release()."""
    boxes = weakref.WeakKeyDictionary()
    hold, pending = False, set()

    def __init__(self, loop):
        self.loop, self.items, self.lock = loop, [], threading.Lock()

    @classmethod
    def of(cls, loop):
        return cls.boxes.get(loop) or cls.boxes.setdefault(loop, cls(loop))

    def put(self, q, m):
        with self.lock:
            self.items.append((q, m))
            first = len(self.items) == 1
        if first:
            if Outbox.hold:
                Outbox.pending.add(self)
            else:
                self._wake()

    def _wake(self):
        try:
            self.loop.call_soon_threadsafe(self.drain)
        except RuntimeError:  # (a closed loop: its client is gone)
            pass

    @classmethod
    def flush(cls):
        while cls.pending:
            try:
                box = cls.pending.pop()
            except KeyError:
                return
            box._wake()

    @classmethod
    def release(cls):
        cls.hold = False
        cls.flush()

    def drain(self):
        with self.lock:
            items, self.items = self.items, []
        for q, m in items:
            q.put_nowait(m)


class Scheduler:
    def __init__(self, eng, start=True):
        self.eng, self.cv, self.heap, self.n = eng, threading.Condition(), [], itertools.count()
        self.prefill, self.decoding = None, []
        self.retry, self.stopped = 0.0, False
        self.late, self.solo = 0.0, False  # decode during prefill: ms behind MIX_MS; the last step left the prefill out
        if getattr(eng, 'on_launch', False) is None:
            eng.on_launch = Outbox.flush
        self.thread = threading.Thread(target=self._worker, daemon=True, name='sched') if start else None
        if start:
            self.thread.start()

    def close(self, timeout=30.0):
        """Server shutdown: stop the worker between iterations, then eng.close() (kept parks and pages to SSD, queued
        writes land: window C fix). Skipped if the worker doesn't stop in time (the engine isn't thread-safe)."""
        with self.cv:
            self.stopped = True
            self.cv.notify_all()
        if self.thread is not None:
            self.thread.join(timeout)
            if self.thread.is_alive():
                print('shutdown: scheduler still busy, cache not flushed', flush=True)
                return
        if hasattr(self.eng, 'close'):
            self.eng.close()

    # ------------------------------------------------------------------ queue
    def submit(self, r):
        with self.cv:
            if r.order is None:  # a preempted request keeps its place in line
                r.order = next(self.n)
                r.t_submit = time.time()
                if not PRIORITY:
                    r.prio = 0
            heapq.heappush(self.heap, (-r.prio, r.order, r))
            self.retry = 0.0
            self.cv.notify()

    def depth(self):
        return len(self.heap)

    def running(self):
        return len(self.decoding) + (self.prefill is not None)

    def active(self):
        return ([self.prefill] if self.prefill is not None else []) + self.decoding

    def _worker(self):
        while not self.stopped:
            try:
                self.iterate()
            except Exception:  # requests report their own errors; the worker never dies
                traceback.print_exc()
                time.sleep(0.5)

    def iterate(self, wait=True):
        """One scheduling iteration (the worker loop; tests call it directly with wait=False)."""
        if not self.running():
            Outbox.release()
        with self.cv:
            while wait and not self.heap and not self.running() and not self.stopped:
                self.cv.wait()
        for r in self.active():
            if r.cancel.is_set():
                M['cancelled'] += 1
                self._end(r, None)
        self._admit()
        if self.running():
            return self._step()
        if wait:
            with self.cv:  # blocked or only cancelled waiters: until a submit or the next retry
                if self.heap:
                    self.cv.wait(max(0.01, self.retry - time.time()) if self.retry else 1.0)

    # ------------------------------------------------------------------ admission
    def _admit(self):
        eng, jump = self.eng, None
        while True:
            with self.cv:
                gone = [it for it in self.heap if it[2].cancel.is_set()]
                if gone:
                    self.heap = [it for it in self.heap if not it[2].cancel.is_set()]
                    heapq.heapify(self.heap)
                q = [it[2] for it in sorted(self.heap, key=lambda it: it[:2])]
            for it in gone:
                M['cancelled'] += 1
                eng.drop_parked(it[2])
            if not q:
                return
            if jump is not None and any(x is jump for x in q):  # short-first: it goes before the prefill it paused
                q = [jump] + [x for x in q if x is not jump]
            head, pf, jump = q[0], self.prefill, None
            if pf is not None:
                if self._short_first(head, pf):
                    self._preempt(pf)
                    jump = head
                    continue
                return  # one prefill at a time
            if self.running() >= eng.slots or time.time() < self.retry:
                return
            e = self._start(head) if eng.can_start(head) else NoRoom('no free pages')
            if e is None:
                return
            head.noroom0 = getattr(head, 'noroom0', None) or time.time()
            if not self.running() and time.time() - head.noroom0 >= NOROOM_S:
                print(f'NoRoom for {NOROOM_S:g} s ({e}), parked {len(eng.parked)}', flush=True)
                self._remove(head)
                self._end(head, 'error', f'KV cache full: no room for {e} after {NOROOM_S:g} s')
                continue
            self.retry = time.time() + 1.0  # (or sooner: any end / preemption / submit resets it)
            return

    def _start(self, r):
        """-> None if r is now the prefill (or failed and ended), else the NoRoom it got."""
        Outbox.release()
        t0 = time.time()
        r.slot = min(set(range(self.eng.slots)) - {x.slot for x in self.decoding})
        try:
            self.eng.start(r)
        except NoRoom as e:
            r.slot = None
            return e
        except Exception as e:
            self._remove(r)
            self._fail(r, e)
            return None
        r.t_start = t0
        if not hasattr(r, 'queue_s'):
            r.queue_s = t0 - getattr(r, 't_submit', t0)
            M['last_queue_s'] = round(r.queue_s, 4)
        self._remove(r)
        self.prefill, r.noroom0, r.chunks_run = r, None, 0
        return None

    def _remove(self, r):
        with self.cv:
            self.heap = [it for it in self.heap if it[2] is not r]
            heapq.heapify(self.heap)

    def _short_first(self, head, pf):
        if not SHORT_FIRST or head.prio != pf.prio or not getattr(pf, 'chunks_run', 0):
            return False
        n = self.eng.uncached(head)
        if n > SHORT_MAX or self.eng.uncached(pf) <= 4 * n:
            return False
        M['short_preemptions'] += 1
        return True

    def _preempt(self, r):
        Outbox.release()
        self.prefill = None
        try:
            self.eng.preempt(r)
        except Exception as e:
            return self._fail(r, e)
        r.slot = None
        M['preemptions'] += 1
        self.submit(r)

    # ------------------------------------------------------------------ steps
    def _step(self):
        pf, dec = self.prefill, list(self.decoding)
        n, mix = 0, MIX_MS > 0 and pf is not None and dec
        if mix and self.late > 0 and not self.solo:  # behind the decode budget: this step is decode-only
            pf = None
        self.solo = bool(mix) and pf is None
        if pf is not None:
            small = MIX_MS <= 0 and self.eng.uncached(pf) < SHORT_MIX
            n = self.eng.chunk if not dec or small else self.eng.mix_chunk
        if dec:
            Outbox.hold = True
        else:  # (no decode step: nothing calls flush; a held wake would wait for the next one)
            Outbox.release()
        t0 = time.time()
        try:
            self.eng.step(pf, n, dec)
        except Exception as e:  # (OutOfMemory: everything in the step fails with 503)
            Outbox.release()
            for r in ([pf] if pf is not None else []) + dec:
                self._fail(r, e)
            return
        dt = time.time() - t0
        if mix:  # credit from cheap steps is capped at one budget (no bank of decode-only steps for later)
            budget = MIX_MS_VIP if max(r.prio for r in dec) > self.prefill.prio else MIX_MS
            self.late = max(-budget, self.late + dt * 1000 - budget)
            M['decode_only_steps'] += self.solo
        else:
            self.late = 0.0
        M['steps'] += 1
        M['step_s'] += dt
        M['decode_rows'] += len(dec)
        if dt > SLOW_S:
            M['slow_steps'] += 1
            if M['slow_steps'] <= 100:
                print(f'slow step {dt:.2f} s: prefill {n if pf else 0} rows, {len(dec)} decodes', flush=True)
        if pf is not None:
            pf.chunks_run += 1
            M['prefill_rows'] += n
            if pf.a >= len(pf.ids) or pf.done:
                self.prefill = None
                if pf.t_first is not None:
                    M['last_ttft_s'] = round(pf.t_first - pf.t_arrive, 4)
                if pf.err is None and not pf.done:
                    self.decoding.append(pf)
                else:
                    self._check(pf)
        for r in dec:
            self._check(r)

    def _check(self, r):
        if r.err is not None:
            self._fail(r, r.err)
        elif r.done:
            self._end(r)
        return r

    # ------------------------------------------------------------------ ends
    def _fail(self, r, e):
        if isinstance(e, BadRequest):
            self._end(r, 'bad', str(e))
        elif isinstance(e, OutOfMemory):
            M['ooms'] += 1
            self._end(r, 'oom', str(e))
        else:
            M['errors'] += 1
            traceback.print_exception(e)
            self._end(r, 'error', f'{type(e).__name__}: {e}')

    def _end(self, r, kind='done', msg=None):
        """r leaves: pages and slot freed, the client told (kind None: the client is gone), metrics."""
        if r is self.prefill:
            self.prefill = None
        elif r in self.decoding:
            self.decoding.remove(r)
        with self.cv:
            self.retry = 0.0
        try:
            self.eng.finish(r)
        except Exception:
            traceback.print_exc()
        r.slot = None
        if kind is not None:
            r.emit(kind, msg)
        st = r.stats
        M['requests'] += 1
        M['prompt_tokens'] += len(r.ids)
        M['cached_tokens'] += r.cached
        M['completion_tokens'] += len(r.out)
        st.setdefault('prompt_tokens', len(r.ids) + r.injected)
        st.setdefault('cached_tokens', r.cached)
