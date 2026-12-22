"""musegine's HTTP server: both API families on one Starlette app (ARCHITECTURE §11; Starlette rather than FastAPI:
~40 µs less per request, same SSE cost, phase 1 measurement in §6).
Run: .venv/bin/python server.py   (env MG_HOST, MG_PORT, MG_SERVED; MG_FAKE=1 serves the FakeEngine, for clients'
plumbing tests without a GPU)"""
import contextlib
import gc
import os

from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

import sched
from api import anthropic, common, openai


async def health(request):
    return JSONResponse({'ok': common.S.eng is not None})


async def metrics(request):
    s, eng = common.S.sched, common.S.eng
    g = dict(sched.M, queue_depth=s.depth() if s else 0, running=s.running() if s else 0,
             batch_size=len(s.decoding) if s else 0, slots=getattr(eng, 'slots', 0),
             parked=len(getattr(eng, 'parked', ())))
    pool = getattr(eng, 'pool', None)
    if pool is not None:  # (the gate scripts read the restore counters: qwengine's disk_state_total)
        g.update(kv_free_pages=pool.free_pages(), parked_bytes=pool.parked_bytes(),
                 gpu_restores=pool.restores['gpu'], disk_restores=pool.restores['disk'])
        if pool.dev.type == 'cuda':
            import torch
            g['vram_allocated_bytes'] = torch.cuda.memory_allocated()
    gauges = ('queue_depth', 'running', 'batch_size', 'slots', 'parked', 'kv_free_pages', 'parked_bytes',
              'vram_allocated_bytes')
    lines = []
    for k, v in g.items():
        kind = 'gauge' if k.startswith('last_') or k in gauges else 'counter'
        name = f'musegine_{k}' + ('_total' if kind == 'counter' else '')
        lines += [f'# TYPE {name} {kind}', f'{name} {v}']
    return PlainTextResponse('\n'.join(lines) + '\n')


routes = [
    Route('/health', health), Route('/metrics', metrics),
    Route('/v1/models', openai.models), Route('/v1/models/{model_id:path}', openai.model),
    Route('/v1/chat/completions', openai.chat_completions, methods=['POST']),
    Route('/v1/completions', openai.completions, methods=['POST']),
    Route('/v1/responses', openai.responses, methods=['POST']),
    Route('/v1/responses/input_tokens', openai.input_tokens, methods=['POST']),
    Route('/v1/messages', anthropic.messages, methods=['POST']),
    Route('/v1/messages/count_tokens', anthropic.count_tokens, methods=['POST']),
]


@contextlib.asynccontextmanager
async def lifespan(app):
    yield
    if common.S.sched is not None:  # graceful shutdown: kept chats' parks and pages reach the SSD (window C fix)
        import asyncio
        await asyncio.get_running_loop().run_in_executor(None, common.S.sched.close)


app = Starlette(routes=routes, lifespan=lifespan)


def serve(eng):
    common.S.eng, common.S.sched = eng, sched.Scheduler(eng)


def main():
    import uvicorn
    if os.environ.get('MG_FAKE') == '1':
        from chat.tok import Tok
        from fake_engine import FakeEngine
        eng = FakeEngine(Tok(os.environ.get('MG_MODEL', os.path.expanduser('~/llm/models/Muse-Glimmer-1.5-30B-NVFP4'))))
    else:
        from engine import Engine  # (phase 2/3)
        eng = Engine()
    gc.collect()
    gc.freeze()
    serve(eng)
    uvicorn.run(app, host=os.environ.get('MG_HOST', '127.0.0.1'), port=int(os.environ.get('MG_PORT', 30000)),
                log_level='info')


if __name__ == '__main__':
    main()
