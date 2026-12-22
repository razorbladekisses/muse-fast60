"""Exercise the public launch command without loading a GGUF."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = json.loads((ROOT / "src/iq2/profiles.json").read_bytes())


class ProfileTest(unittest.TestCase):
    def launch(self, profile, *extra, fails=False):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                ROOT / "src/run.py",
                "iq2",
                profile,
                "--dry-run",
                "--models",
                ROOT,
                "--devices",
                "0",
                *extra,
            ],
            capture_output=True,
            text=True,
        )
        if fails:
            self.assertNotEqual(proc.returncode, 0)
            return proc.stderr
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_shared_iq2_server(self):
        expected = ROOT / "build-iq2" / "bin" / "llama-server.exe"
        for profile in ("38c", "38b", "38b-sparse", "38a", "standard"):
            with self.subTest(profile=profile):
                cmd = self.launch(profile)["command"]
                self.assertEqual(Path(cmd[0]), expected.resolve())
                draft = "draft" if profile == "standard" else "fast_draft"
                self.assertEqual(Path(cmd[cmd.index("-md") + 1]).name, CONFIG[draft])
        self.assertEqual(self.launch("38a"), self.launch("1m"))
        override = ROOT / "custom" / "llama-server.exe"
        self.assertEqual(Path(self.launch("38c", "--server", override)["command"][0]), override.resolve())

    def test_aliases(self):
        base = self.launch("38c")
        self.assertEqual(base, self.launch("1m-38c"))
        self.assertEqual(base, self.launch("1m", "--long-cache", "38c"))
        self.assertEqual(base["devices"], "0")
        cmd = base["command"]
        self.assertIn("--no-mmproj", cmd)
        self.assertIn("--offline", cmd)
        self.assertNotIn("--slot-save-path", cmd)
        for key, value in {
            "--host": "127.0.0.1",
            "-c": "1048576",
            "-np": "1",
            "-ub": "64",
            "-b": "128",
            "--spec-draft-n-max": "15",
            "--device": "CUDA0",
            "--spec-draft-device": "CUDA0",
        }.items():
            self.assertEqual(cmd[cmd.index(key) + 1], value)
        self.assertEqual(Path(cmd[cmd.index("-md") + 1]).name, CONFIG["fast_draft"])
        self.assertEqual(Path(cmd[cmd.index("-m") + 1]).name, CONFIG["target"])
        opt = base["settings"]
        for key in (
            "MUSE_LC_38C",
            "MUSE_LC_38C_REUSE",
            "MUSE_LC_38C_TREE16",
            "MUSE_LC_ADAPT_DRAFT",
            "MUSE_LC_QUESTION",
            "MUSE_LC_Q4",
        ):
            self.assertEqual(opt[key], "1")
        self.assertEqual(opt["MUSE_LC_38C_OBSERVE"], "64")
        self.assertNotIn("MUSE_LC_DIRECT_HISTORY", opt)
        self.assertNotIn("MUSE_LC_38C_TRACE", opt)

    def test_adaptive_refresh(self):
        key = "MUSE_LC_38C_ADAPTIVE_REFRESH"
        base = self.launch("38c", "--adaptive-refresh", "off")
        self.assertNotIn(key, base["settings"])
        active = self.launch("38c", "--adaptive-refresh")
        self.assertEqual(active, self.launch("38c"))
        self.assertEqual(active["command"], base["command"])
        self.assertEqual(active["settings"], base["settings"] | {key: "1"})
        self.assertEqual(active, self.launch("1m", "--long-cache", "38c", "--adaptive-refresh", "on"))
        for mode in ("pages", "checks"):
            self.assertEqual(
                self.launch("38c", "--adaptive-refresh", mode)["settings"], base["settings"] | {key: mode}
            )
        self.assertIn("requires IQ2 38c", self.launch("38b", "--adaptive-refresh", fails=True))

    def test_previous_presets(self):
        q = self.launch("38b")
        c = self.launch("38c")
        self.assertTrue(q["settings"].items() <= c["settings"].items())
        for name in ("1m", "38b", "38b-sparse"):
            cfg = self.launch(name)
            args = cfg["command"]
            self.assertNotIn("MUSE_LC_38C", cfg["settings"])
            self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "7")
        self.assertNotIn("MUSE_LC_Q4", self.launch("1m")["settings"])

    def test_invalid_combinations(self):
        self.assertIn("already selects", self.launch("38c", "--long-cache", "question", fails=True))
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            self.assertIn(
                "existing directory", self.launch("38c", "--slot-save-path", directory / "missing", fails=True)
            )
            cmd = self.launch("38c", "--slot-save-path", directory)["command"]
            self.assertEqual(Path(cmd[cmd.index("--slot-save-path") + 1]), directory.resolve())
            server = directory / "llama-server.exe"
            server.write_bytes(b"unused")
            self.assertIn(
                "ggml-cuda.dll", self.launch("38c", "--server", server, "--verify-runtime", fails=True)
            )
