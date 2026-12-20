"""Phase 2, CPU, real weights (slow: every step reads the whole NVFP4 checkpoint, ~minutes per token): text, image and
video chat requests through server.py on the real engine's torch path, greedy, a few tokens each. Opt-in:
    MG_REAL=1 nice -n 19 .venv/bin/python -m pytest -s tests/test_phase2_engine_real.py     (MG_MODEL, MG_EDIT)"""
import base64
import io
import os
import subprocess

import pytest
from PIL import Image
from starlette.testclient import TestClient

pytestmark = pytest.mark.skipif(os.environ.get('MG_REAL') != '1', reason='slow real-weights run: set MG_REAL=1')
EDIT = os.environ.get('MG_EDIT', os.path.expanduser(
    '~/llm/models/Muse-Glimmer-1.5-30B-Uncensored-edit/abliteration_edit.safetensors'))


def test_real_server_text_image_video(tmp_path):
    import server
    from engine import Engine
    eng = Engine(edit=EDIT, pool_tokens=8192, cache_dir=str(tmp_path / 'cache'))
    server.serve(eng)
    cl = TestClient(server.app)
    b = io.BytesIO()
    Image.radial_gradient('L').resize((112, 84)).convert('RGB').save(b, 'PNG')
    img = 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()
    vid = tmp_path / 'v.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=112x112:rate=2', '-t', '2',
                    '-pix_fmt', 'yuv420p', str(vid)], check=True)
    url = 'data:video/mp4;base64,' + base64.b64encode(vid.read_bytes()).decode()
    for content in ('What is 2 + 2?', [{'type': 'image_url', 'image_url': {'url': img}}, {'type': 'text', 'text':
                                       'Describe the image.'}],
                    [{'type': 'video_url', 'video_url': {'url': url}},
                     {'type': 'text', 'text': 'Describe the video.'}]):
        r = cl.post('/v1/chat/completions', json=dict(messages=[{'role': 'user', 'content': content}], max_tokens=3,
                                                      temperature=0, reasoning_effort='low'))
        assert r.status_code == 200, r.text
        j = r.json()
        print(j['usage'], repr(j['choices'][0]['message']), flush=True)
        assert j['usage']['completion_tokens'] == 3
