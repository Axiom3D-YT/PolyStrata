"""Regression tests for prefix/breakpoint caching when requests contain images."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(SERVE_DIR), str(TERMINAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve import server as srv  # noqa: E402


class _FakeTok:
    def __init__(self):
        self._vocab = {
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<|vision_start|>": 10,
            "<|image_pad|>": 11,
            "<|vision_end|>": 12,
        }
        self._next = 100

    def encode(self, text: str, parse_special: bool = True):
        if parse_special and text in self._vocab:
            return [self._vocab[text]]
        out = []
        for tok in text.split():
            if parse_special and tok in self._vocab:
                out.append(self._vocab[tok])
            else:
                if tok not in self._vocab:
                    self._vocab[tok] = self._next
                    self._next += 1
                out.append(self._vocab[tok])
        return out or [99]


class _FakeTemplate:
    def __init__(self, tok: _FakeTok):
        self.tok = tok

    def render(self, messages, tools=None, **kwargs):
        parts = []
        for m in messages:
            parts.append("<|im_start|>")
            c = m.get("content")
            if isinstance(c, list):
                for item in c:
                    if item.get("type") == "image":
                        parts.append("<|vision_start|> <|image_pad|> <|vision_end|>")
                    elif item.get("type") == "text":
                        parts.append(item.get("text", ""))
            elif isinstance(c, str):
                parts.append(c)
            parts.append("<|im_end|>")
        return " ".join(parts)


class TestVisionCacheMarks(unittest.TestCase):
    def _make_service(self):
        svc = object.__new__(srv.Service)
        svc.tok = _FakeTok()
        svc.template = _FakeTemplate(svc.tok)
        svc.image_marks = ("<|image_pad|>", "<|vision_start|>", None)
        svc.turn_ids = {svc.tok.encode("<|im_start|>")[0]}
        svc.qwen4 = False
        svc.preserve_thinking = False
        svc.PREFIX_END = "<|im_end|>"
        svc._head_prefix_ids = lambda msgs, tools, kw, strip_inkling_effort=False: svc.tok.encode(
            svc.template.render(msgs, tools), parse_special=True
        )
        return svc

    def test_anthropic_cache_marks_resolved_with_images(self):
        svc = self._make_service()
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": [
                {"type": "image", "source": "img1"},
                {"type": "text", "text": "What is this?"},
            ]},
            {"role": "assistant", "content": "It is a cat."},
            {"role": "user", "content": "Thanks!"},
        ]
        raw_ids = svc.tok.encode(svc.template.render(messages), parse_special=True)
        expanded_ids = svc._expand_image_pads(raw_ids, [4], exact=True)
        bps = [
            {"kind": "system_end"},
            {"kind": "messages", "messages": 2},
        ]
        marks = svc.resolve_anthropic_cache_marks(
            {"messages": messages}, messages, None, {}, expanded_ids,
            has_images=True, breakpoints=bps, image_counts=[4],
        )
        self.assertEqual(len(marks), 2)
        self.assertTrue(all(1 <= m < len(expanded_ids) - 1 for m in marks))
        self.assertLess(marks[0], marks[1])

    def test_geni_emits_prefix_at_and_extra_marks(self):
        eng = object.__new__(srv.StrataEngine)
        eng.hy4_engine = False
        eng.split_engine = False
        eng.info = {"prefix_at": 1, "shared_prefix_mib": 256, "radix_prefix": 1}
        eng.turn_ids = {1}
        eng.prompt_end = set()
        eng.lock = __import__("threading").Lock()
        eng.proc = mock.MagicMock()
        eng.wlock = None
        eng._send_gen = mock.MagicMock()
        eng.can_stop = False
        eng.dead = False
        eng.last = {"finish": "stop"}
        eng._parse_done = mock.MagicMock()
        eng.lp_lines = None

        ids = [1, 100, 101, 2, 1, 10, 11, 11, 12, 102, 2]
        sampling = {srv.PREFIX_AT_KEY: 4, srv.EXTRA_MARKS_KEY: (4, 9)}
        import queue
        import threading
        eng.lines = queue.Queue()
        for line in ("RESUME 0\n", "T 2\n", "DONE stop 1\n"):
            eng.lines.put(line)
        cancel = threading.Event()
        list(eng._generate_solo_once(ids, 4, sampling, cancel, embeddings=Path("fake.sve")))

        eng._send_gen.assert_called_once()
        sent_keys = eng._send_gen.call_args[0][2]
        self.assertIn("prefix_at=4", sent_keys)
        self.assertIn("extra_marks=4,9", sent_keys)


if __name__ == "__main__":
    unittest.main()
