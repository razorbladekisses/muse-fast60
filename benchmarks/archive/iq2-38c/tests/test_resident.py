"""GPU-resident attention settings must be independent of the Muse server flags."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
import resident


class ResidentProfile(unittest.TestCase):
    def setUp(self):
        self.args = dict(
            server=Path("llama-server.exe"),
            model=Path("generic.gguf"),
            key_file=Path("local.key"),
            port=8080,
            device="0",
            context=132096,
            verify=False,
        )

    def test_baseline_has_the_same_native_options(self):
        cmd, enabled = resident.prepare(**self.args)
        ref, baseline = resident.prepare(**self.args, enabled=False)
        self.assertEqual(cmd, ref)
        self.assertEqual(baseline, {"CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual(enabled["MUSE_LC_38C_INITIAL"], "48")
        self.assertEqual(enabled["MUSE_LC_38C_ROWS"], "24576")
        self.assertNotIn("-md", cmd)
        self.assertNotIn("MUSE_HOST_KV", enabled)
        self.assertIn("--no-mmproj", cmd)
        self.assertIn("--no-context-shift", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        with patch.dict(
            os.environ,
            {"MUSE_HOST_KV": "1", "LLAMA_ARG_DEVICE": "CUDA1", "GGML_CUDA_REPLAY": "1", "MUSE_LC_38C": "1"},
        ):
            env = resident.environment(baseline)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            for k in ("MUSE_HOST_KV", "LLAMA_ARG_DEVICE", "GGML_CUDA_REPLAY", "MUSE_LC_38C"):
                self.assertNotIn(k, env)

    def test_no_selection_for_short_context_or_excess_budget(self):
        for options in (dict(context=65536), dict(context=131072, rows=131072)):
            _, env = resident.prepare(**(self.args | options))
            self.assertNotIn("MUSE_LC_38C", env)

    def test_adaptive_refresh(self):
        cmd, settings = resident.prepare(**self.args, adaptive_refresh=True)
        previous, cfg = resident.prepare(**self.args)
        self.assertEqual(cmd, previous)
        self.assertEqual(settings, cfg | {"MUSE_LC_38C_ADAPTIVE_REFRESH": "1"})
        for limit in [dict(enabled=False), dict(context=65536), dict(rows=131072, context=131072)]:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                resident.prepare(**(self.args | limit), adaptive_refresh=True)

    def test_layout_guards(self):
        for options in (
            dict(rows=4300),
            dict(device="0,1"),
            dict(kv="invalid"),
            dict(context=1048577),
            dict(initial=-1),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                resident.prepare(**(self.args | options))

    def test_flags(self):
        with tempfile.TemporaryDirectory() as td:
            cmd, cfg = resident.prepare(
                **self.args, initial=32, kv="f16", rows=32768, trace=True, cache=Path(td)
            )
            for flag in ("-ctk", "-ctv"):
                self.assertEqual(cmd[cmd.index(flag) + 1], "f16")
            self.assertEqual(cmd[cmd.index("--slot-save-path") + 1], str(Path(td).resolve()))
            self.assertEqual(cfg["MUSE_LC_38C_TRACE"], "1")
            self.assertEqual(cfg["MUSE_LC_38C_INITIAL"], "32")
            self.assertEqual(cfg["MUSE_LC_38C_ROWS"], "32768")
