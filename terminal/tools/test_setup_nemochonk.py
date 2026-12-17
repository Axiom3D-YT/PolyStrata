"""Tests for setup.py's Mistral 5 Nano (NemoChonk): its pinned MXFP4_MOE file, the 64K default context, its local
chat template, and the install by strata-poly's steps (text only, one card).

    python -m unittest tools.test_setup_nemochonk
"""
from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from tools import test_setup_glm as glm_tests  # noqa: E402

FAM = setup.FAMILIES["nemochonk"]
FILE1 = "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf"
FILE2 = "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00002-of-00002.gguf"


class Pins(unittest.TestCase):
    def test_the_file_and_pins(self):
        self.assertEqual(list(setup.family_models("nemochonk")), ["MXFP4_MOE"])
        self.assertRegex(FAM["hf"], r"^https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/"
                                   r"[0-9a-f]{40}/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE/$")
        self.assertEqual([setup.model_file(FAM, "MXFP4_MOE", i) for i in (1, 2)], [FILE1, FILE2])
        self.assertEqual(setup.model_shards(FAM, "MXFP4_MOE"), 2)
        self.assertEqual(FAM["sha256"][FILE1], (31282506496, "49135fb4e723d9f8756642bb64b0b9b3aa467a59a3498468509f462d72ab34ed"))
        self.assertEqual(FAM["sha256"][FILE2], (22100037408, "d8b7bbf6b827438a287b2e8472941ebcc6c9eecf4861cc7115ca918d96e90bd7"))
        self.assertAlmostEqual((FAM["sha256"][FILE1][0] + FAM["sha256"][FILE2][0]) / 1e9,
                               FAM["models"]["MXFP4_MOE"]["download_gb"], delta=0.05)
        self.assertEqual(setup.POLY_GGUF_ARCHS["nemochonk"], ("nemochonk",))
        self.assertEqual(FAM["row_bytes"], 12288)
        self.assertEqual(FAM["default_context"], 65536)
        self.assertIn(204800, FAM["contexts"])
        self.assertTrue(FAM["one_card"])
        self.assertTrue((ROOT / FAM["local_template"]).is_file())


class Main(unittest.TestCase):
    setUp, tearDown, main = glm_tests.Main.setUp, glm_tests.Main.tearDown, glm_tests.Main.main

    def setUp(self):
        glm_tests.Main.setUp(self)
        (self.t / "serve").mkdir(exist_ok=True)
        shutil.copyfile(ROOT / FAM["local_template"], self.t / FAM["local_template"])

    def test_install(self):
        self.downloads, self.runs, self.verified = [], [], []
        code, out, cfg = self.main(family="nemochonk", model="MXFP4_MOE", ram=64.0, vram=16.0)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.downloads, [FAM["hf"] + FILE1, FAM["hf"] + FILE2])
        self.assertEqual(self.verified, [(FILE1, *FAM["sha256"][FILE1]), (FILE2, *FAM["sha256"][FILE2])])
        tag = "nemochonk-MXFP4_MOE"
        pack = self.t / "data" / "packs" / tag.lower()
        self.assertEqual([Path(r[1]).name for r in self.runs], ["strata_tokenizer.py"])
        self.assertEqual(Path(self.runs[0][self.runs[0].index("--gguf") + 1]), self.t / "models" / tag / FILE1)
        args = cfg["args"]
        self.assertEqual(Path(args[args.index("--model") + 1]), self.t / "models" / tag / FILE1)
        self.assertEqual(args[args.index("--max-context") + 1], "65536")
        self.assertEqual(Path(args[args.index("--expert-profile") + 1]), pack / "expert-profile.txt")
        for flag in ("--draft-model", "--tail-skip", "--kv", "--prompt-batch"):
            self.assertNotIn(flag, args)
        self.assertEqual(cfg["model_name"], "mistral-5-nano-mxfp4_moe")
        self.assertEqual(cfg["display_name"], "Mistral 5 Nano (NemoChonk) MXFP4_MOE")
        self.assertNotIn("vision", cfg)
        self.assertEqual((pack / "tokenizer" / "chat_template.jinja").read_text(),
                         (ROOT / FAM["local_template"]).read_text())

    def test_the_context_question_recommends_64k_and_offers_200k(self):
        code, out, _ = self.main(family="nemochonk", model="MXFP4_MOE", ram=64.0, vram=16.0,
                                 answers={"Context": "3", "Keep several": "n"})
        self.assertEqual(code, 0, out)
        lines = [ln for ln in out.splitlines() if "tokens" in ln and ")" in ln]
        self.assertTrue(any(ln.strip().startswith("3) 64K tokens") and "(recommended" in ln for ln in lines), lines)
        self.assertTrue(any(ln.strip().startswith("5) 200K tokens") for ln in lines), lines)

    def test_a_kv_format_it_has_not_is_named(self):
        code, out, cfg = self.main(["--kv", "q8_0"], family="nemochonk", model="MXFP4_MOE", ram=64.0, vram=16.0)
        self.assertEqual(code, 0, out)
        self.assertIn("not used with Mistral 5 Nano (NemoChonk)", out)
        self.assertNotIn("--kv", cfg["args"])


if __name__ == "__main__":
    unittest.main()
