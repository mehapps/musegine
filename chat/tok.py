"""Tokenizer: the checkpoint's tokenizer.json through the `tokenizers` library (no transformers at runtime).

Byte-level BPE, 200,000 merges-based tokens + 2,048 added special tokens (ids 200000..202047), every one of the form
`<|...|>`. Rendered prompts carry special tokens as text; the template escapes `<|` in caller text, so encode() can let
the library match specials anywhere, which is what HF's tokenizer does on the same string (test_level0_chat.py).
"""
import os

from tokenizers import Tokenizer

BOS, EOS, EOM, EOT = 200000, 200001, 200007, 200008
START, MESSAGE = 200022, 200023
IMAGE_START, IMAGE_END, VID_START, VID_END, VID_SEP = 200080, 200081, 200082, 200083, 200087
VIDEO, PATCH = 200091, 200092
STOP = (EOS, EOT)  # generation_config eos_token_id; <|eom|> ends a message, not the turn
VOCAB = 202048
FIRST_SPECIAL = 200000


def _byte_decoder():
    """Inverse of GPT-2's bytes_to_unicode (what the ByteLevel pre-tokenizer maps bytes to)."""
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Tok:
    def __init__(self, model_dir):
        self.tk = Tokenizer.from_file(os.path.join(model_dir, 'tokenizer.json'))
        if self.tk.get_vocab_size(with_added_tokens=True) != VOCAB:
            raise ValueError(f'unexpected vocabulary size in {model_dir}')
        dec = _byte_decoder()
        self.special = {}
        self._bytes = [b''] * VOCAB
        for s, i in self.tk.get_vocab(with_added_tokens=True).items():
            if i >= FIRST_SPECIAL:
                self.special[s] = i
                self._bytes[i] = s.encode()
            else:
                self._bytes[i] = bytes(dec[c] for c in s)
        names = {'<|begin_of_text|>': BOS, '<|end_of_text|>': EOS, '<|eom|>': EOM, '<|eot|>': EOT, '<|start|>': START,
                 '<|message|>': MESSAGE, '<|image_start|>': IMAGE_START, '<|image_end|>': IMAGE_END,
                 '<|vid_start|>': VID_START, '<|vid_end|>': VID_END, '<|vid_frame_separator|>': VID_SEP,
                 '<|video|>': VIDEO, '<|patch|>': PATCH}
        if any(self.special.get(k) != v for k, v in names.items()) or len(self.special) != VOCAB - FIRST_SPECIAL:
            raise ValueError(f'unexpected special tokens in {model_dir}')

    def encode(self, text):
        """Prompt text (special tokens as text) -> ids. No BOS added: the template writes it."""
        return self.tk.encode(text, add_special_tokens=False).ids

    def token_bytes(self, i):
        return self._bytes[i]

    def decode(self, ids):
        """Bytes -> text, U+FFFD for invalid / cut UTF-8."""
        return b''.join(self._bytes[i] for i in ids).decode('utf-8', 'replace')
