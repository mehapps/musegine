"""The oracle prompt set: full conversations (teacher-forced, the assistant replies included), rendered with the
official chat template through plain jinja2 and tokenized with HF `tokenizers`, media placeholders expanded the way
the processor does it. Images go through transformers' image processor; video frames are synthetic, already at a
1.5-compatible size (multiples of 56 px, <= 256 cells), and patchified here like the video processor does.

    python oracle/prompts.py --out data/prompts.pt     # writes a list of {name, ids, media}
"""

import argparse
import json
import os
import sys

import jinja2
import numpy as np
import torch
from PIL import Image, ImageDraw
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import ref  # noqa: E402

MODEL = os.environ.get("MG_MODEL", "/models/Muse-Glimmer-1.5-30B-NVFP4")
LEVEL1 = ["chat", "tools", "json", "image", "video", "license"]  # <= 2k tokens each
LEVEL2 = LEVEL1 + ["reasoning", "long16k"]


def render(messages, **kw):
    with open(os.path.join(MODEL, "chat_template.jinja")) as f:
        src = f.read()
    # `{% generation %}` is a transformers-only tag (marks assistant tokens); it renders its body unchanged
    src = src.replace("{%- generation %}", "{%- if true %}").replace("{%- endgeneration %}", "{%- endif %}")

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
    return env.from_string(src).render(messages=messages, bos_token="<|begin_of_text|>", **kw)


def tok():
    return Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))


def expand(ids, media, t):
    """Replace each <|patch|> / <|video|> placeholder by the processor's token layout for the matching media item."""
    sid = t.token_to_id
    out, k = [], 0
    for i in ids:
        if i not in (ref.IMAGE_PAD, ref.VIDEO_PAD):
            out.append(i)
            continue
        px, (gt, gh, gw), video = media[k]
        k += 1
        assert video == (i == ref.VIDEO_PAD)
        if not video:
            out += [sid("<|image_start|>")] + [ref.IMAGE_PAD] * ref.tokens_for((gt, gh, gw), False) + [sid("<|image_end|>")]
            continue
        per = ref.tokens_for((1, gh, gw), True)
        out.append(sid("<|vid_start|>"))
        for g in range(gt):  # frames sampled at 2 fps, one stamp per temporal pair
            out += t.encode(f"Time: {g * 2 / 2.0:.1f}s", add_special_tokens=False).ids + [ref.VIDEO_PAD] * per
            out.append(sid("<|vid_frame_separator|>") if g < gt - 1 else sid("<|vid_end|>"))
    assert k == len(media)
    return torch.tensor(out)


def test_image():
    """A 672x448 test card: colored shapes, text, a gradient (deterministic)."""
    im = Image.new("RGB", (672, 448), (235, 235, 230))
    d = ImageDraw.Draw(im)
    for x in range(672):
        d.line([(x, 380), (x, 448)], fill=(x * 255 // 671, 80, 255 - x * 255 // 671))
    d.rectangle([40, 40, 220, 200], fill=(220, 40, 40))
    d.ellipse([280, 50, 440, 210], fill=(40, 90, 220))
    d.polygon([(520, 210), (600, 50), (650, 210)], fill=(40, 170, 60))
    d.text((60, 260), "MUSEGINE ORACLE 42", fill=(0, 0, 0), font_size=48)
    return im


def image_media(im):
    from transformers import AutoImageProcessor

    out = AutoImageProcessor.from_pretrained(MODEL)(images=[im], return_tensors="pt")
    return out["pixel_values"], tuple(out["image_grid_thw"][0].tolist()), False


def video_media(frames=8, h=448, w=560):
    """A ball moving left to right over a counter, `frames` frames at 2 fps, patchified like the video processor
    ((temporal, channel, row, col) per patch, mean/std 0.5)."""
    vid = []
    for f in range(frames):
        im = Image.new("RGB", (w, h), (20, 20, 30))
        d = ImageDraw.Draw(im)
        x = 40 + f * (w - 120) // (frames - 1)
        d.ellipse([x, h // 2 - 40, x + 80, h // 2 + 40], fill=(250, 200, 40))
        d.text((20, 20), f"frame {f + 1}", fill=(255, 255, 255), font_size=36)
        vid.append(np.asarray(im))
    v = torch.from_numpy(np.stack(vid)).permute(0, 3, 1, 2).float() / 255  # [F, 3, h, w]
    v = (v - 0.5) / 0.5
    gt, gh, gw = frames // 2, h // ref.PATCH, w // ref.PATCH
    p = v.view(gt, 2, 3, gh, ref.PATCH, gw, ref.PATCH).permute(0, 3, 5, 1, 2, 4, 6)
    return p.reshape(gt * gh * gw, -1).contiguous(), (gt, gh, gw), True


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]


def conversations():
    with open(os.path.join(ROOT, "LICENSE")) as f:
        lic = f.read()
    with open(os.path.join(ROOT, "ARCHITECTURE.md")) as f:
        arch = f.read()
    C = {}
    C["chat"] = (dict(reasoning_effort="medium"), [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "What is the difference between a process and a thread? Two sentences."},
        {"role": "assistant", "reasoning": "Keep it to two sentences: memory isolation vs shared address space.",
         "content": "A process is an independent program with its own memory space, while a thread is a unit of "
                    "execution inside a process. Threads of the same process share memory, so they communicate "
                    "cheaply but need synchronization."}])
    C["tools"] = (dict(tools=TOOLS, reasoning_effort="low"), [
        {"role": "user", "content": "Is it warm in Lisbon right now?"},
        {"role": "assistant", "reasoning": "Need the weather tool for Lisbon.", "content": "",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Lisbon", "unit": "c"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"temp_c": 21, "sky": "sunny"})},
        {"role": "assistant", "content": "Yes: it is 21 °C and sunny in Lisbon, so it's pleasantly warm."}])
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "year": {"type": "integer"}},
              "required": ["name", "year"]}
    C["json"] = (dict(response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": schema}},
                      reasoning_effort="high"), [
        {"role": "user", "content": "Which programming language did Guido van Rossum release first, and when?"},
        {"role": "assistant", "reasoning": "Python, first released in 1991.", "content": '{"name": "Python", "year": 1991}'}])
    C["image"] = (dict(reasoning_effort="low"), [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the shapes and read the text."}]},
        {"role": "assistant", "content": "There is a red square on the left, a blue circle in the middle and a green "
                                          "triangle on the right, above a gradient band. The text says \"MUSEGINE ORACLE 42\"."}])
    C["video"] = (dict(reasoning_effort="low"), [
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Which way does the ball move?"}]},
        {"role": "assistant", "content": "The yellow ball moves from the left edge to the right edge across the frames."}])
    C["license"] = (dict(reasoning_effort="low"), [
        {"role": "user", "content": "Summarize section 4 of this license in one paragraph.\n\n" + lic[:6500]},
        {"role": "assistant", "content": "Section 4 lets you redistribute the work or derivatives in any medium, with "
                                          "or without modifications, provided you give recipients a copy of the license, "
                                          "mark modified files, keep copyright, patent, trademark and attribution notices, "
                                          "and pass on any NOTICE file's attributions. You may add your own license "
                                          "terms for your modifications as long as your use complies with this License."}])
    C["reasoning"] = (dict(reasoning_effort="xhigh"), [
        {"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05. How long is the trip?"},
        {"role": "assistant", "reasoning": "From 9:40 to 12:40 is 3 hours; 12:40 to 13:05 is 25 minutes. Total 3 h 25 min.",
         "content": "The trip takes 3 hours and 25 minutes."},
        {"role": "user", "content": "And if it is 15% slower?"},
        {"role": "assistant", "reasoning": "205 minutes * 1.15 = 235.75 minutes = 3 h 55.75 min.",
         "content": "About 3 hours and 56 minutes (205 min × 1.15 ≈ 235.75 min)."}])
    C["long16k"] = (dict(reasoning_effort="low"), [
        {"role": "user", "content": "Here is a design document and a license.\n\n" + arch[:48000] + "\n\n" + lic
                                    + "\n\nWhich section of the design document covers the edit, and what does it say about the post-norm?"},
        {"role": "assistant", "content": "Section 3.4 covers it: the edit is applied at runtime to the raw o_proj and "
                                          "down_proj outputs, y' = y − s·v·(vᵀy), before the post-norm, and v already "
                                          "contains the post-norm gain, so it is never recomputed from the checkpoint's "
                                          "norm weights."}])
    return C


def build(names):
    t = tok()
    out = []
    for name in names:
        kw, msgs = conversations()[name]
        media = []
        for m in msgs:
            for part in m["content"] if isinstance(m["content"], list) else []:
                if part["type"] == "image":
                    media.append(image_media(test_image()))
                elif part["type"] == "video":
                    media.append(video_media())
        text = render(msgs, **kw)
        ids = expand(t.encode(text, add_special_tokens=False).ids, media, t)
        out.append({"name": name, "ids": ids, "media": media, "text": text})
        print(f"{name}: {len(ids)} tokens, media {[g for _, g, _ in media]}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data/prompts.pt"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(build(LEVEL2), args.out)
