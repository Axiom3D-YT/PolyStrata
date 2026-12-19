"""Tests for Mistral 5 Nano (NemoChonk) on the server: its bundled template, its `tekken-num3` pre-tokenizer and the
`[THINK]` / `[TOOL_CALLS]name[ARGS]` reply parser.

    python -m unittest serve.test_mistral
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve.frontend import (ChatTemplate, MistralOutputParser, effort_kwargs, forced_call, mistral_forced_call,
                            parser_for_template, use_family)
from strata_tokenizer import Tokenizer

TEMPLATE = ROOT / "serve" / "mistral_nemochonk.jinja"
TOOLS = [{"name": "get_weather", "description": "The weather in a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]


class Template(unittest.TestCase):
    def setUp(self):
        use_family("mistral")
        self.t = ChatTemplate(TEMPLATE)

    def test_renders_system_tools_and_reasoning_effort(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
        tools = [{"type": "function", "function": t} for t in TOOLS]
        prompt = self.t.render(msgs, tools=tools, reasoning_effort="low")
        self.assertEqual(prompt, '[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", '
                                 '"function": {"name": "get_weather", "description": "The weather in a city.", '
                                 '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]'
                                 '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                                 '[INST]Hi[/INST]')
        self.assertTrue(self.t.caps["supports_tools"])
        self.assertTrue(self.t.caps["supports_tool_calls"])

    def test_renders_reasoning_and_tool_results(self):
        msgs = [{"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": "", "reasoning_content": "need weather",
                 "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "content": "sunny", "tool_call_id": "c1"}]
        p = self.t.render(msgs, tools=[{"type": "function", "function": t} for t in TOOLS],
                          bos_token="<s>", eos_token="</s>")
        self.assertIn("[THINK]need weather[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>", p)
        self.assertIn("[TOOL_RESULTS]sunny[/TOOL_RESULTS]", p)

    def test_renders_an_image_as_the_img_marker(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]
        self.assertIn("[IMG]", self.t.render(msgs))

    def test_effort_words_and_forced_call(self):
        self.assertEqual(effort_kwargs("medium"), {"reasoning_effort": "high"})
        self.assertEqual(effort_kwargs("xhigh"), {"reasoning_effort": "max"})
        self.assertEqual(effort_kwargs(False), {"reasoning_effort": "low"})
        force = forced_call({"type": "function", "function": {"name": "get_weather"}}, TOOLS)
        self.assertEqual(mistral_forced_call(force), "[TOOL_CALLS]get_weather[ARGS]")


class Parser(unittest.TestCase):
    def parser(self, tools=TOOLS):
        return MistralOutputParser(thinking=True, tools=tools, stream_tools=True, declared_only=False,
                                   call_format="mistral")

    def feed_all(self, p, text):
        evs = []
        for ch in text:
            evs += p.feed(ch)
        return evs + p.finish("stop")

    def test_thinking_content_and_two_calls(self):
        text = ('[THINK]need the weather[/THINK]Checking. [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"} '
                '[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}')
        evs = self.feed_all(self.parser(), text)
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "need the weather")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Checking.  ")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls],
                         [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Rome"})])
        started = [e.call for e in evs if e.kind == "tool_start"]
        self.assertEqual([c.id for c in started], [c.id for c in calls])
        self.assertEqual([c.id for e in evs if e.kind == "tool_args" for c in (e.call,)], [c.id for c in calls])

    def test_undeclared_tool_and_broken_json_stay_text(self):
        evs = self.feed_all(self.parser(), '[TOOL_CALLS]other[ARGS]{"x": 1}')
        self.assertFalse([e for e in evs if e.kind == "tool_call"])
        self.assertIn('[TOOL_CALLS]other[ARGS]{"x": 1}', "".join(e.text for e in evs if e.kind == "content"))

    def test_parser_selected_from_template(self):
        self.assertIs(parser_for_template(TEMPLATE.read_text(encoding="utf-8")), MistralOutputParser)


class Pretokenizer(unittest.TestCase):
    def test_tekken_num3_digits_are_right_aligned_groups_of_three(self):
        t = Tokenizer(["a"], [], pre="tekken-num3")
        self.assertEqual(t._pieces("Hello WORLD 12345 678901 42x"),
                         ["Hello", " WORLD", " ", "12", "345", " ", "678", "901", " ", "42", "x"])
        self.assertTrue(t.ignore_merges)


if __name__ == "__main__":
    unittest.main()
