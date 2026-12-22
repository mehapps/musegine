"""Window C fix: the server's shutdown (lifespan) stops the scheduler and closes the engine, so kept chats' parks and
pages reach the SSD before the process exits."""
from starlette.testclient import TestClient

import sched
import server
from api import common as C


class Eng:
    on_launch, slots, closed = None, 1, 0

    def close(self):
        self.closed += 1


def test_shutdown_closes_engine():
    eng = Eng()
    server.serve(eng)
    try:
        with TestClient(server.app):
            assert C.S.sched.thread.is_alive() and not eng.closed
        assert eng.closed == 1 and not C.S.sched.thread.is_alive()
    finally:
        C.S.eng = C.S.sched = None


def test_close_waits_for_worker():
    """close() runs eng.close() only after the worker has left its loop (the engine isn't thread-safe)."""
    eng = Eng()
    s = sched.Scheduler(eng)
    s.close(timeout=5)
    assert eng.closed == 1 and not s.thread.is_alive()
